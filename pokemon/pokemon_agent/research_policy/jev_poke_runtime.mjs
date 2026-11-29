import {readFile, mkdir, writeFile} from "node:fs/promises";
import {dirname, join} from "node:path";
import {createRequire, stripTypeScriptTypes} from "node:module";
import {createInterface} from "node:readline";
import {pathToFileURL} from "node:url";

const [mode, runtime, showdown] = process.argv.slice(2);
if (mode === "prepare") {
    const sources = JSON.parse(await readFile(join(runtime, "sources.json"), "utf8"));
    await writeFile(join(runtime, "package.json"), '{"type":"module"}\n');
    for (const name of sources) {
        const path = join(runtime, "policy", name + ".js");
        await mkdir(dirname(path), {recursive: true});
        const source = await readFile(join(runtime, "source", name + ".ts"), "utf8");
        await writeFile(path, stripTypeScriptTypes(source, {mode: "transform"}));
    }
    // The adapter owns the sole provider transport. No upstream API or dex client is loaded.
    await mkdir(join(runtime, "policy", "jev"), {recursive: true});
    await writeFile(join(runtime, "policy", "jev", "client.js"), "export const callAttemptsOf = () => undefined;\n");
    await writeFile(join(runtime, "policy", "dex", "livedata.js"),
        'export const fetchDataFile = () => { throw new Error("Offline dex only") };\n' +
        'export const filterDataTable = (_, table) => table;\n');
} else if (mode === "run") {
    const open = name => import(pathToFileURL(join(runtime, "policy", name + ".js")));
    const {decideChoice} = await open("decide/policy");
    const {resetHardDirectives} = await open("decide/hard-directives");
    const {BattleTracker} = await open("state/tracker");
    const {normalizeSpecies, normalizeMoves} = await open("dex/index");
    const {typechartFromDamageTaken} = await open("state/calc");
    const {Dex} = createRequire(import.meta.url)(join(showdown, "dist", "sim", "dex.js"));
    const dex = {
        species: normalizeSpecies(Object.fromEntries(Dex.species.all().map(s => [s.id, s]))),
        moves: normalizeMoves(Object.fromEntries(Dex.moves.all().map(m => [m.id, m]))),
        typechart: typechartFromDamageTaken(Dex.types.all()),
        source: "local-course-showdown",
    };
    const output = payload => process.stdout.write(JSON.stringify(payload) + "\n");
    const logger = {warn() {}, error() {}, decision() {}};
    let running = null;
    let resolveAnswers = null;

    async function choose(message) {
        const {seat, request, log, consult, budgetMs} = message;
        if (!["p1", "p2"].includes(seat) || request?.side?.id !== seat || !Array.isArray(log)) {
            throw new Error("Expected a seat-scoped public observation");
        }
        if (request.teamPreview) resetHardDirectives();
        const tracker = new BattleTracker("local-course", seat);
        for (const line of log) {
            if (!/^\|(request|split|debug|showteam|t:)\|/.test(line)) tracker.handleLine(line);
        }
        tracker.state.ourSideId = seat;
        const jev = consult ? {
            decide({state, questions}) {
                return new Promise(resolve => {
                    resolveAnswers = resolve;
                    output({kind: "questions", state, questions});
                });
            },
        } : null;
        const result = await decideChoice({
            dex, tracker, request, jev, logger, battleId: "local-course",
            cfg: {jevMock: !consult, sendRqid: false, jevContextLevel: 2, jevDecisionBudgetMs: budgetMs},
        });
        output({kind: "choice", chosen: result?.chosen, fallback: result?.fallback});
    }

    const lines = createInterface({input: process.stdin, crlfDelay: Infinity});
    output({kind: "ready"});
    for await (const line of lines) {
        const message = JSON.parse(line);
        if (message.kind === "answers") {
            if (resolveAnswers) {
                resolveAnswers({answers: message.answers, usage: {}, latencyMs: message.latencyMs});
                resolveAnswers = null;
            }
            continue;
        }
        if (running !== null) await running;
        running = choose(message).catch(error => output({kind: "error", message: error.message}))
            .finally(() => { resolveAnswers = null; });
    }
    if (running !== null) await running;
} else {
    throw new Error("Expected prepare or run");
}
