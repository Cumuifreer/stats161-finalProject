"use strict";

const readline = require("node:readline");
const {choiceText, movingOptions, view} = require("../showdown.cjs");
const {branch, prepare} = require("../search.cjs").research;
const {playStep} = require("../planning_rollout.cjs");

// The two continuation policies are implemented by the same mechanics adapter.
// Collect both sets of commands before submitting either side's real command.
function commands(battle, interaction) {
    const original = Object.getOwnPropertyDescriptor(battle, "choose");
    const selected = {};
    battle.choose = (side, command) => {
        selected[side] = command;
        return true;
    };
    try {
        return playStep(battle, movingOptions, choiceText, interaction) ? selected : null;
    } finally {
        if (original) Object.defineProperty(battle, "choose", original);
        else delete battle.choose;
    }
}

function finish(battle, actor, foe, actorStyle, foeStyle, deadline = Infinity) {
    for (let turns = 0; !battle.ended && turns < 140; turns++) {
        if (performance.now() >= deadline) return null;
        if (actorStyle === foeStyle) {
            if (!playStep(battle, movingOptions, choiceText, actorStyle)) return null;
            continue;
        }
        const own = commands(battle, actorStyle);
        const opponent = commands(battle, foeStyle);
        if (!own || !opponent) return null;
        const pair = {[actor]: own[actor], [foe]: opponent[foe]};
        for (const side of battle.sides) {
            if (pair[side.id] && !battle.choose(side.id, pair[side.id])) return null;
        }
    }
    return battle.ended ? (battle.winner ? Number(battle.winner === actor) : .5) : null;
}

const styles = [[false, false], [false, true], [true, false], [true, true]];
let cards;

function material(side) {
    return side.pokemon.reduce((score, mon) =>
        score + (mon.fainted ? 0 : .5 + .5 * mon.hp / mon.maxhp), 0) / 4;
}

function earlyValue(battle, actor, foe, interaction, full, deadline) {
    // The branch is already at the next regular turn. Continue through
    // two more turns and resolve any forced replacements there.
    const until = battle.turn + 2;
    let count = 0;
    while (!battle.ended && (battle.turn < until || battle.requestState !== "move")) {
        if (count++ >= 14 || performance.now() >= deadline ||
            !playStep(battle, movingOptions, choiceText, interaction)) return null;
    }
    const value = battle.ended ?
        (battle.winner ? (battle.winner === actor ? 1 : -1) : 0) :
        material(battle.getSide(actor)) - material(battle.getSide(foe));
    if (!full) return [null, value];
    const outcome = finish(battle, actor, foe, interaction, interaction, deadline);
    return outcome === null ? null : [outcome, value];
}

function precision(request) {
    const deadline = performance.now() + request.budget_ms;
    const worlds = request.setups.map(setup => prepare(setup, cards, view));
    const failed = worlds.find(world => world.reason);
    if (failed) return {reason: failed.reason, pairs: 0, elapsed: []};
    const actor = request.setups[0].seat;
    const foe = actor === "p1" ? "p2" : "p1";
    const outcomes = [];
    const elapsed = [];
    for (const {world, reply, style, seed, hp, full} of request.trials) {
        if (style !== 0 && style !== 3) throw new Error("Precision requires equal continuation styles");
        const start = performance.now();
        const values = request.options.map(ours => {
            if (performance.now() >= deadline) return null;
            return branch(worlds[world], {[actor]: ours, [foe]: reply}, seed, hp, actor,
                choiceText, movingOptions, false, 1, false,
                battle => earlyValue(battle, actor, foe, style === 3, full, deadline), deadline);
        });
        elapsed.push(performance.now() - start);
        if (performance.now() >= deadline) return {reason: "budget", pairs: outcomes.length, elapsed};
        if (values.includes(null)) return {reason: "incomplete", pairs: outcomes.length, elapsed};
        outcomes.push(values);
    }
    return {outcomes, pairs: outcomes.length, elapsed};
}

function terminalPair(root, actor, options, reply, style, seed, hp, deadline, withMaterial = false) {
    const foe = actor === "p1" ? "p2" : "p1";
    const [ownStyle, foeStyle] = styles[style];
    return options.map(action => {
        if (performance.now() >= deadline) return null;
        return branch(root, {[actor]: action, [foe]: reply}, seed, hp, actor,
            choiceText, movingOptions, false, 1, false, battle => {
                if (!withMaterial) return finish(battle, actor, foe, ownStyle, foeStyle, deadline);
                const immediate = material(battle.getSide(actor)) - material(battle.getSide(foe));
                const outcome = finish(battle, actor, foe, ownStyle, foeStyle, deadline);
                return outcome === null ? null : [outcome, immediate];
            }, deadline);
    });
}

function probe(request, withMaterial = false) {
    const deadline = performance.now() + request.budget_ms;
    const worlds = request.setups.map(setup => prepare(setup, cards, view));
    const failure = worlds.find(world => world.reason);
    if (failure) return {reason: failure.reason, pairs: 0, elapsed: []};
    const actor = request.setups[0].seat;
    const outcomes = [];
    const elapsed = [];
    for (const {world, reply, style, seed, hp} of request.trials) {
        const start = performance.now();
        const pair = terminalPair(worlds[world], actor, request.options, reply, style, seed, hp, deadline, withMaterial);
        elapsed.push(performance.now() - start);
        if (performance.now() >= deadline) return {reason: "budget", pairs: outcomes.length, elapsed};
        if (pair.includes(null)) return {reason: "incomplete", pairs: outcomes.length, elapsed};
        outcomes.push(withMaterial ? pair : pair[1] - pair[0]);
    }
    return {outcomes, pairs: outcomes.length, elapsed};
}

function matrix(request) {
    const root = prepare(request.setup, cards, view);
    if (root.reason) return {reason: root.reason};
    const actor = request.setup.seat;
    const foe = actor === "p1" ? "p2" : "p1";
    return {values: request.options.map(ours => request.replies.map(reply =>
        styles.map(([ownStyle, foeStyle]) => request.seeds.map((seed, i) =>
            branch(root, {[actor]: ours, [foe]: reply}, seed, i % 2 ? .75 : .25, actor,
                choiceText, movingOptions, false, 1, false,
                battle => finish(battle, actor, foe, ownStyle, foeStyle), Infinity)
        ))
    ))};
}

readline.createInterface({input: process.stdin}).on("line", line => {
    try {
        const request = JSON.parse(line);
        let result;
        if (request.command === "configure") {
            cards = new Map(request.cards.map(card =>
                [card.species.toLowerCase().replace(/[^a-z0-9]/g, ""), card]));
            result = {ready: true};
        } else if (request.command === "matrix" && cards) {
            result = matrix(request);
        } else if (request.command === "probe" && cards) {
            result = probe(request);
        } else if (request.command === "action-effect" && cards) {
            result = probe(request, true);
        } else if (request.command === "precision" && cards) {
            result = precision(request);
        } else {
            throw new Error("Unknown crossed finalist request");
        }
        process.stdout.write(JSON.stringify(result) + "\n");
    } catch (error) {
        process.stdout.write(JSON.stringify({error: error.message}) + "\n");
    }
});
