/* Apply EZPE's reviewed outcome scorer to public course hypotheses. */
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { createRequire, stripTypeScriptTypes } = require("node:module");
const readline = require("node:readline");
const { pathToFileURL } = require("node:url");

function prepare(root) {
    const source = fs.readFileSync(path.join(root, "native-source.ts"), "utf8");
    const compiled = stripTypeScriptTypes(source, { mode: "transform" });
    fs.writeFileSync(path.join(root, "native.mjs"), compiled, { flag: "wx" });
}

function moveCommand(engine, world, action, toID) {
    const orders = ["slot_0", "slot_1"].map((name, slot) => {
        const atom = action[name];
        return engine.slotOptions(world, 0, slot).find(candidate => {
            if (candidate.kind !== atom.type) return false;
            if (atom.type === "pass") return true;
            if (atom.type === "switch") return toID(candidate.species) === toID(atom.species);
            return candidate.id === atom.move_id && (candidate.target ?? 0) === atom.target;
        });
    });
    return orders.every(Boolean) ? engine.joinChoice(orders) : null;
}

function opponentCommands(engine, world, seeds) {
    const orders = seeds.map((seed, i) => {
        let value = seed[0] + (seed[1] << 16);
        const rng = () => {
            value = (Math.imul(1664525, value) + 1013904223) >>> 0;
            return value / 2 ** 32;
        };
        return engine.joinChoice(engine.policyChoice(world, 1, rng, i === 0 ? 5 : 30));
    });
    return [...new Set(orders)];
}

function scoreCommands(engine, simulator, native, request, config) {
    const world = engine.build(request.state, request.public_seed);
    try {
        if (world.requestState !== "move") return { reason: "no_move_request" };
        const replies = opponentCommands(engine, world, request.seeds);
        const ranked = [];
        let evaluated = 0;
        for (const [index, action] of request.menu.entries()) {
            const command = moveCommand(engine, world, action, simulator.toID);
            if (command === null) continue;
            const values = [];
            for (const reply of replies) {
                const scores = [];
                for (const seed of request.seeds) {
                    const branch = engine.clone(world);
                    try {
                        branch.prng = new simulator.PRNG(seed);
                        scores.push(native.scoreCourseTurn(branch, command, reply, config));
                        evaluated++;
                    } finally {
                        branch.destroy();
                    }
                }
                values.push(scores.reduce((a, b) => a + b, 0) / scores.length);
            }
            const average = values.reduce((a, b) => a + b, 0) / values.length;
            const weighting = config.opponentAggregation;
            const score = weighting.expectedWeight * average + weighting.worstCaseWeight * Math.min(...values);
            if (Number.isFinite(score)) ranked.push({ index, score });
        }
        ranked.sort((a, b) => b.score - a.score || a.index - b.index);
        return { order: ranked.map(entry => entry.index), evaluated };
    } finally {
        world.destroy();
    }
}

async function serve(root, quicksilver) {
    const source = createRequire(pathToFileURL(quicksilver));
    const engine = source(quicksilver);
    const simulator = source("@pkmn/sim");
    const native = await import(pathToFileURL(path.join(root, "native.mjs")));
    native.configure(simulator);
    const config = JSON.parse(fs.readFileSync(path.join(root, "scoring.json"), "utf8"));
    const lines = readline.createInterface({ input: process.stdin });
    for await (const line of lines) {
        let answer;
        try {
            answer = scoreCommands(engine, simulator, native, JSON.parse(line), config);
        } catch (error) {
            answer = { error: error instanceof Error ? error.message : String(error) };
        }
        process.stdout.write(JSON.stringify(answer) + "\n");
    }
}

const [mode, root, quicksilver] = process.argv.slice(2);
if (mode === "prepare") prepare(path.resolve(root));
else if (mode === "run") serve(path.resolve(root), path.resolve(quicksilver)).catch(error => {
    process.stderr.write(error.message + "\n");
    process.exitCode = 1;
});
else throw new Error("Specify prepare or run");
