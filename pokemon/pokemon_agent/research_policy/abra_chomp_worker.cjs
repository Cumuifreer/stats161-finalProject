"use strict";

const path = require("node:path");
const readline = require("node:readline");
const {Battle, Teams, Dex} = require(process.argv[3]);

const formatid = "gen9vgc2025regi";
const dex = Dex.forFormat(formatid);
const moves = dex.moves.all();
globalThis.courseChompDex = dex;
globalThis.MC = {moves: Object.fromEntries(moves.map(move => [move.id, move]))};

function neutral(own, foe, calculate) {
    // This is an isolated public-set damage calculation with fixed illustrative rolls.
    const battle = new Battle({formatid, seed: [183, 117, 29, 83]});
    try {
        battle.setPlayer("p1", {name: "p1", team: Teams.pack([own])});
        if (foe) battle.setPlayer("p2", {name: "p2", team: Teams.pack([foe])});
        return calculate(battle, battle.sides[0].pokemon[0], battle.sides[1]?.pokemon[0]);
    } finally {
        battle.destroy();
    }
}

const M = {
    MEDI_SPREAD: new Set(moves.filter(move => ["allAdjacent", "allAdjacentFoes"].includes(move.target)).map(move => move.id)),
    buildBody(row) {
        return neutral(row, null, (_, mon) => ({row, st: {hp: mon.maxhp}, speed: mon.getActionSpeed(),
            moves: row.moves.map(move => dex.moves.get(move).id)}));
    },
    dmgRange(own, foe, move, _field, spread) {
        if (move.category === "Status") return {min: 0, max: 0};
        return neutral(own.row, foe.row, (battle, source, target) => {
            const damage = percent => {
                battle.randomizer = value => Math.floor(percent * value / 100);
                const active = battle.dex.getActiveMove(move.id);
                active.spreadHit = spread;
                active.willCrit = Boolean(active.willCrit);
                active.hit = 1;
                return battle.actions.getDamage(source, target, active, true) || 0;
            };
            const hits = Array.isArray(move.multihit) ? move.multihit : [move.multihit || 1, move.multihit || 1];
            return {min: hits[0] * damage(85), max: hits[1] * damage(100)};
        });
    },
    hitProb(_own, _foe, id) {
        const accuracy = dex.moves.get(id).accuracy;
        return accuracy === true ? 1 : accuracy / 100;
    },
    movePriority(id) { return dex.moves.get(id).priority; },
    effSpeed(body) { return body.speed; },
};

const engine = require(path.join(process.argv[2], "solver/chomp/v1/chomp1.js")).create({API: {M}});

readline.createInterface({input: process.stdin}).on("line", line => {
    try {
        const {row} = JSON.parse(line);
        const before = engine.scorer.COUNTERS.oov;
        const result = engine.solve({mine: row.own, theirs: row.foe}, {deadline: Date.now() + 3500});
        const selected = engine.sample(result, row.draw);
        process.stdout.write(JSON.stringify({order: selected.order, value: result.value,
            gap: result.exploit.lp_gap, support: result.support.length,
            out_of_vocab: result.counters.oov - before, ms: result.ms}) + "\n");
    } catch (error) {
        process.stdout.write(JSON.stringify({error: error.message}) + "\n");
    }
});
