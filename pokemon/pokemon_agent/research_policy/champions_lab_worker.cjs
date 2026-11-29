"use strict";

const {createHash} = require("node:crypto");
const {createRequire} = require("node:module");
const path = require("node:path");
const readline = require("node:readline");
const {pathToFileURL} = require("node:url");

async function serve(runtime, simulator) {
    const simRequire = createRequire(simulator);
    const PS = simRequire("@pkmn/sim");
    const {build, clone} = simRequire(simulator);
    const CALC = require(path.join(runtime, "calc/dist/index.js"));
    globalThis.championsLabCourse = {PS, CALC};
    const load = name => import(pathToFileURL(path.join(runtime, "src/engine", name)));
    const {HeuristicPlayer} = await load("policy/heuristic.ts");
    const {SearchPlayer} = await load("policy/search.ts");
    const {buildView} = await load("view.ts");
    const {analyzePreview} = await load("policy/preview.ts");
    const {rng} = await load("stats.ts");
    const dex = PS.Dex.forFormat("gen9vgc2025regi");
    const bridge = {
        data: {
            natures: PS.Dex.natures.all().map(nature => ({
                id: nature.id, name: nature.name, plus: nature.plus, minus: nature.minus,
            })),
            typeChart: Object.fromEntries(dex.types.all().map(type => [type.name, true])),
        },
        getMove(name) {
            const move = dex.moves.get(name);
            if (!move.exists) return undefined;
            return {...move, flags: Object.keys(move.flags), spread: spreadMoves.has(move.target)};
        },
        getSpecies(name) {
            const species = dex.species.get(name);
            return species.exists ? species : undefined;
        },
        megaForStone() { return undefined; },
        effectiveness(type, defenders) {
            if (!dex.getImmunity(type, defenders)) return 0;
            return 2 ** dex.getEffectiveness(type, defenders);
        },
    };
    const stream = readline.createInterface({input: process.stdin});
    for await (const line of stream) {
        const branches = [];
        let result;
        try {
            const {state, seed, phase, mode, seen, legal} = JSON.parse(line);
            if (phase === "team_preview") {
                const [myTeam, oppTeam] = state.sides.map(side => side.mons.map(mon => mon.set));
                const outcome = analyzePreview(bridge, {myTeam, oppTeam}, rng(seed)());
                result = {bring: outcome.chosen.map(index => dex.species.get(myTeam[index].species).id)};
            } else {
                const battle = build(state, seed);
                branches.push(battle);
                battle.p1.name = "p1";
                battle.p2.name = "p2";
                const known = new Set(seen.map(PS.toID));
                // The opponent's synthetic bench is a hypothesis. Mark only publicly revealed members.
                for (const mon of battle.p2.pokemon) {
                    if (known.has(mon.species.id) || known.has(mon.baseSpecies.id)) mon.previouslySwitchedIn = 1;
                }
                const assumed = (species, set) => battle.p2.pokemon.find(mon =>
                    mon.set.species === set.species || mon.species.name === species)?.set.evs || {};
                const view = buildView(battle, "p1", assumed);
                if (!view.request || !(view.request.active || view.request.forceSwitch)) {
                    process.stdout.write(JSON.stringify({unavailable: true}) + "\n");
                    continue;
                }
                for (const slot of view.request.active || []) if (slot) slot.canMegaEvo = false;
                const player = new HeuristicPlayer(bridge, {seed});
                const base = player.choose(view);
                let selected = base;
                if (mode === "champions-lab-search-course" && !view.request.forceSwitch) {
                    const search = new SearchPlayer(bridge, {seed, myK: 4, oppK: 3, samples: 1, depth: 1});
                    selected = search.choose(view, {fork: () => ({
                        make(tag) {
                            const copy = clone(battle);
                            const digest = createHash("sha256").update(JSON.stringify([seed, tag])).digest();
                            copy.resetRNG(Array.from({length: 4}, (_, i) => digest.readUInt16LE(i * 2)));
                            branches.push(copy);
                            return copy;
                        },
                    })});
                }
                const actual = project(selected, battle, legal);
                const fallback = project(base, battle, legal);
                result = {index: actual ?? fallback, searched: branches.length > 1,
                    changed: actual !== undefined && actual !== fallback};
            }
        } catch (error) {
            result = {error: error instanceof Error ? error.message : String(error)};
        } finally {
            for (const battle of branches) battle.destroy();
        }
        process.stdout.write(JSON.stringify(result) + "\n");
    }
}

const spreadMoves = new Set(["allAdjacent", "allAdjacentFoes"]);

function selection(text, battle) {
    const options = text.split(",").map(word => word.trim().split(/\s+/));
    if (options.length !== 2) return undefined;
    return options.map(([kind, value, loc], slot) => {
        if (kind === "pass") return {type: "pass"};
        const index = Number(value) - 1;
        if (kind === "switch") return {type: "switch", species: battle.p1.pokemon[index]?.species.id};
        const move = battle.p1.activeRequest.active?.[slot]?.moves[index];
        return {type: "move", move_id: move?.id, target: loc ? Number(loc) : 0};
    });
}

function project(choice, battle, legal) {
    const plans = selection(choice, battle);
    if (!plans) return undefined;
    const matching = (a, b) => a.type === b.type && (a.type === "move" ?
        (a.move_id === b.move_id && a.target === b.target) : a.type === "switch" ? a.species === b.species : true);
    const index = legal.findIndex(action => matching(action.slot_0, plans[0]) && matching(action.slot_1, plans[1]));
    return index < 0 ? undefined : index;
}

const [, , command, root, simulator] = process.argv;
if (command !== "run") throw new Error("Specify run");
serve(path.resolve(root), path.resolve(simulator)).catch(error => {
    process.stderr.write(error.stack + "\n");
    process.exitCode = 1;
});
