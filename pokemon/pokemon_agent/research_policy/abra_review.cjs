/* Reproduce inference with ABRA's published MAG and DODUO weights. */
"use strict";

const { performance } = require("node:perf_hooks");
const { load } = require("./abra_engine.cjs");
const { commit, files } = require("./abra_source.json");

const model = load(...process.argv.slice(2));

const seats = ["p1", "p2"];
const species = [
    ["gholdengo", "incineroar", "amoonguss", "pelipper", "dragonite", "arcanine"],
    ["rillaboom", "grimmsnarl", "farigiraf", "fluttermane", "gyarados", "baxcalibur"],
];
const moves = [
    ["makeitrain", "shadowball", "protect", "nastyplot"],
    ["fakeout", "knockoff", "flareblitz", "partingshot"],
];
const sheets = Object.fromEntries(seats.map((seat, i) => [seat, species[i].map((id, j) => ({
    species: id, species_id: id, item: j === 0 ? "lifeorb" : "", moves: moves[j] || ["protect", "terablast"],
}))]));
const board = Object.fromEntries(Object.entries(sheets).map(([seat, sheet]) => [seat, {
    active: [0, 1],
    conditions: {},
    mons: sheet.map(({ species: id, item }, i) => ({
        species: id, item, i, seen: i < 2, fnt: false, hp: 100, max: 100, boosts: {}, vol: {},
    })),
}]));
const row = {
    game: { sheets, teamsize: { p1: 4, p2: 4 }, brought_seen: { p1: [0, 1, 2, 3], p2: [0, 1] } },
    turns: [{ n: 1, state: { sides: board, pseudo: {} }, actions: { p1: {}, p2: {} } }],
};
const first = model.predict(row, 0, "p1");
const mass = first?.cells.reduce((total, cell) => total + cell.p, 0);
if (!(Math.abs(mass - 1) < 1e-8)) throw new Error("ABRA failed to return a normalized joint policy");

const samples = [];
for (let index = 0; index < 40; index++) {
    const start = performance.now();
    model.predict(row, 0, "p1");
    if (index >= 6) samples.push(performance.now() - start);
}
samples.sort((a, b) => a - b);
process.stdout.write(JSON.stringify({
    stage: "synthetic doubles inference smoke",
    commit,
    valid_cells: first.cells.length,
    native_top3: first.top(3),
    p95_ms: samples[Math.floor(.95 * samples.length)],
    parameters: Object.values({ ...model.M.params, ...model.D.params })
        .reduce((total, array) => total + array.flat(Infinity).length, 0),
    files,
}) + "\n");
