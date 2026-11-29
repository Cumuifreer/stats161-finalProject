/* Bridge the published MAG/DODUO scores to exact course actions. */
"use strict";

const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const { files } = require("./abra_source.json");

function load(source, showdown) {
    for (const [file, digest] of Object.entries(files)) {
        const actual = createHash("sha256").update(readFileSync(path.resolve(source, file))).digest("hex");
        if (actual !== digest) throw new Error(`Unexpected ABRA source file ${file}`);
    }
    process.env.SHOWDOWN_PATH = path.resolve(showdown);
    return require(path.resolve(source, "solver/mag/infer.js")).load();
}

function indexOfChoice(slot, move, side, slotIndex) {
    if (!slot) return move.type === "pass" ? 0 : -1;
    if (move.type === "switch") {
        const index = side.indexOf(move.species.toLowerCase().replace(/[^a-z0-9]/g, ""));
        return slot.cands.findIndex(candidate => candidate.attr.sw && candidate.attr.to === index);
    }
    if (move.type !== "move") return -1;
    // ABRA target classes are foe A, foe B, partner, self, auto.
    const tc = move.target > 0 ? move.target - 1
        : move.target === 0 ? 4 : -move.target - 1 === slotIndex ? 3 : 2;
    const exact = slot.cands.findIndex(candidate => (
        candidate.attr.mv === move.move_id && candidate.attr.tc === tc && !candidate.attr.mega
    ));
    if (exact !== -1 || move.target !== 0) return exact;
    // Showdown may omit an explicit target when only one is selectable.
    const remaining = slot.cands.map((candidate, i) => [candidate, i]).filter(([candidate]) => (
        candidate.attr.mv === move.move_id && !candidate.attr.mega
    ));
    return remaining.length === 1 ? remaining[0][1] : -1;
}

function rank(model, { row, seat, actions }) {
    const decision = model.decide(row, row.turns.length - 1, seat);
    if (decision.slots.every(slot => slot === null)) return { mapped: 0 };
    const species = row.game.sheets[seat].map(mon => mon.species_id);
    const { joint, mag } = model.logits(decision);
    let selected, factorized, best = -Infinity, bestMag = -Infinity, mapped = 0;
    for (const [index, action] of actions.entries()) {
        const left = indexOfChoice(decision.slots[0], action.slot_0, species, 0);
        const right = indexOfChoice(decision.slots[1], action.slot_1, species, 1);
        if (left < 0 || right < 0 || !Number.isFinite(joint[left][right])) continue;
        mapped++;
        if (joint[left][right] > best) {
            selected = index;
            best = joint[left][right];
        }
        if (mag[left][right] > bestMag) {
            factorized = index;
            bestMag = mag[left][right];
        }
    }
    return { selected, factorized, mapped };
}

async function run(source, showdown) {
    const model = load(source, showdown);
    const lines = readline.createInterface({ input: process.stdin });
    for await (const line of lines) {
        let result;
        try {
            result = rank(model, JSON.parse(line));
        } catch (error) {
            result = { error: error.message };
        }
        process.stdout.write(JSON.stringify(result) + "\n");
    }
}

if (require.main === module) {
    run(...process.argv.slice(2)).catch(error => {
        process.stderr.write(error.message + "\n");
        process.exitCode = 1;
    });
}

module.exports = { load, rank };
