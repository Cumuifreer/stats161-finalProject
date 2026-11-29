"use strict";

const readline = require("node:readline");
const {choiceText, movingOptions, view} = require("../showdown.cjs");
const {branch, prepare} = require("../search.cjs").research;
const {playStep} = require("../planning_rollout.cjs");

let cards;

function label(request) {
    const root = prepare(request.setup, cards, view);
    if (root.reason) return {reason: root.reason};
    const actor = request.setup.seat;
    const foe = actor === "p1" ? "p2" : "p1";
    function terminal(battle, seat, interaction) {
        for (let step = 0; !battle.ended && step < 140; step++) {
            if (!playStep(battle, movingOptions, choiceText, interaction)) return null;
        }
        return battle.ended ? (battle.winner ? Number(battle.winner === seat) : .5) : null;
    }
    const matrix = request.options.map(own => request.replies.map(other => request.seeds.map((seed, i) =>
        branch(root, {[actor]: own, [foe]: other}, seed, i % 2 === 0 ? .25 : .75, actor, choiceText, movingOptions,
            false, 1, i < 2, (battle, seat) => terminal(battle, seat, i < 2), Infinity))));
    return {matrix};
}

readline.createInterface({input: process.stdin}).on("line", line => {
    try {
        const request = JSON.parse(line);
        let result;
        if (request.command === "configure") {
            cards = new Map(request.cards.map(card =>
                [card.species.toLowerCase().replace(/[^a-z0-9]/g, ""), card]));
            result = {ready: true};
        } else if (request.command === "label" && cards) {
            result = label(request);
        } else {
            throw new Error("Unknown public finalist request");
        }
        process.stdout.write(JSON.stringify(result) + "\n");
    } catch (error) {
        process.stdout.write(JSON.stringify({error: error.message}) + "\n");
    }
});
