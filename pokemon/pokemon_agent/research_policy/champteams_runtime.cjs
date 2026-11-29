/* Build and run the audited ChampTeams Arena slice against reconstructed hypotheses. */
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { createRequire, stripTypeScriptTypes } = require("node:module");
const { pathToFileURL } = require("node:url");
const readline = require("node:readline");

function prepare(root, quicksilver) {
    const shim = path.join(root, "sim-shared.mjs");
    fs.writeFileSync(shim, [
        'import { createRequire } from "node:module";',
        `const simulation = createRequire(${JSON.stringify(pathToFileURL(quicksilver).href)})("@pkmn/sim");`,
        "export const {Battle, Dex, State, Teams, toID} = simulation;",
    ].join("\n"), {flag: "wx"});
    const source = path.join(root, "source");
    for (const name of fs.readdirSync(source, {recursive: true})) {
        if (!name.endsWith(".ts")) continue;
        const input = path.join(source, name);
        const output = path.join(root, "policy", name.replace(/\.ts$/, ".mjs"));
        let js = stripTypeScriptTypes(fs.readFileSync(input, "utf8"), {mode: "transform"});
        js = js.replace(/\bfrom\s+(['"])([^'"]+)\1/g, (entry, quote, target) => {
            if (target === "@pkmn/sim") {
                return "from " + JSON.stringify(pathToFileURL(shim).href);
            }
            if (!target.startsWith(".")) throw new Error(`Unexpected dependency ${target}`);
            const imported = path.resolve(path.dirname(input), target);
            const suffix = fs.existsSync(imported + ".ts") ? ".mjs" : "/index.mjs";
            const t = path.relative(path.dirname(output), path.join(root, "policy",
                path.relative(source, imported)) + suffix).split(path.sep).join("/");
            return "from " + JSON.stringify(t.startsWith(".") ? t : "./" + t);
        });
        fs.mkdirSync(path.dirname(output), {recursive: true});
        fs.writeFileSync(output, js, {flag: "wx"});
    }
}

async function serve(root, quicksilver) {
    const source = createRequire(pathToFileURL(quicksilver));
    const { build } = source(quicksilver);
    const { ARENA_CFG, chooseActionCfg } = await import(pathToFileURL(path.join(root, "policy/bot/policy.mjs")));
    const { planBring } = await import(pathToFileURL(path.join(root, "policy/bot/team-select.mjs")));
    if (ARENA_CFG.perfectInfo || ARENA_CFG.lookahead !== 1) throw new Error("Expected Arena's public-mode configuration");
    const rl = readline.createInterface({input: process.stdin});
    for await (const line of rl) {
        let result;
        let hypothesis;
        try {
            const { state, seed, phase } = JSON.parse(line);
            hypothesis = build(state, seed);
            if (phase === "team_preview") {
                const order = planBring(hypothesis.p1.pokemon, hypothesis.p2.pokemon, 4);
                const species = order.map(position => hypothesis.p1.pokemon[position - 1].species.id);
                process.stdout.write(JSON.stringify({bring: species}) + "\n");
                continue;
            }
            const selected = chooseActionCfg(hypothesis, "p1", ARENA_CFG, undefined, null);
            const slots = selected?.action.slots.map(slot => {
                if (slot.kind === "switch") {
                    const pokemon = hypothesis.p1.pokemon[slot.switchTo - 1];
                    return {type: "switch", species: pokemon.species.id};
                }
                if (slot.kind === "pass") return {type: "pass"};
                const suffix = slot.choice.split(" ");
                return {type: "move", move_id: slot.moveId, target: suffix.length > 2 ? Number(suffix[2]) : 0};
            });
            result = {slots, score: selected?.score};
        } catch (error) {
            result = {error: error instanceof Error ? error.message : String(error)};
        } finally {
            hypothesis?.destroy();
        }
        process.stdout.write(JSON.stringify(result) + "\n");
    }
}

const [command, root, quicksilver] = process.argv.slice(2);
if (command === "prepare") prepare(path.resolve(root), path.resolve(quicksilver));
else if (command === "run") serve(path.resolve(root), path.resolve(quicksilver)).catch(error => {
    process.stderr.write(error.message + "\n");
    process.exitCode = 1;
});
else throw new Error("Specify prepare or run");
