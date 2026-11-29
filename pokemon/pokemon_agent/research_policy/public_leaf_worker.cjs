"use strict";

const readline = require("node:readline");
const {Battle} = require("pokemon-showdown");
const {choiceText, movingOptions, view} = require("../showdown.cjs");
const {branch, prepare, positionValue} = require("../search.cjs").research;
const {playStep} = require("../planning_rollout.cjs");
const {features} = require("../position85.cjs");
const {value} = require("../planning_value.cjs");

function continuation(source, seed, seat, interaction) {
    const battle = Battle.fromJSON(source);
    battle.restart(() => {});
    battle.resetRNG(seed);
    try {
        for (let step = 0; !battle.ended && step < 140; step++) {
            if (!playStep(battle, movingOptions, choiceText, interaction)) return null;
        }
        return battle.ended ? (battle.winner ? Number(battle.winner === seat) : .5) : null;
    } finally {
        battle.destroy();
    }
}

function counterfactuals(snapshot, request, positionModel) {
    const actor = request.seat;
    const foe = actor === "p1" ? "p2" : "p1";
    const matrix = [];
    for (const ours of request.ours) {
        const row = [];
        for (const theirs of request.replies) {
            const observations = [];
            const label = (battle, seat) => {
                const base = positionValue(battle, seat);
                if (battle.ended) {
                    observations.push({score: base, terminal: base / 10 + .5});
                    return base;
                }
                const score = .68 * value(battle, seat, positionModel) + .32 * base;
                const snapshot = JSON.stringify(battle.toJSON());
                const targets = [false, true].map(interaction => request.draws.map(seed =>
                    continuation(snapshot, seed, seat, interaction)));
                observations.push({features: features(battle, seat, positionModel.pressure), score, static: base, targets});
                return score;
            };
            const result = branch(snapshot, {[actor]: ours, [foe]: theirs}, request.root_seed, .5,
                actor, choiceText, movingOptions, false, 2, true, label, Infinity);
            row.push(Number.isFinite(result) && observations.length ? observations : null);
        }
        matrix.push(row);
    }
    return {matrix};
}

let cards;
let model;
let root;
function handle(request) {
    if (request.command === "configure") {
        const id = value => value.toLowerCase().replace(/[^a-z0-9]/g, "");
        cards = new Map(request.cards.map(card => [id(card.species), card]));
        model = request.position_model;
        return {ready: true};
    }
    if (request.command === "prepare") {
        root = prepare(request, cards, view);
        return root.reason ? {reason: root.reason} : {views: root.views};
    }
    if (request.command === "counterfactuals" && root?.state) {
        return counterfactuals(root, request, model);
    }
    throw new Error("Unknown public leaf research command");
}

readline.createInterface({input: process.stdin}).on("line", line => {
    try {
        process.stdout.write(JSON.stringify(handle(JSON.parse(line))) + "\n");
    } catch (error) {
        process.stdout.write(JSON.stringify({error: error.message}) + "\n");
    }
});
