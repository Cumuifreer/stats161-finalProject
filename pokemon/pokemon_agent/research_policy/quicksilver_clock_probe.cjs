'use strict';

// Instrument a private copy of the pinned public engine in this diagnostic process.
const fs = require('node:fs');
const readline = require('node:readline');
const { createRequire } = require('node:module');
const { once } = require('node:events');
const { Worker } = require('node:worker_threads');

function replaceOnce(text, before, after) {
    if (text.split(before).length !== 2) throw new Error('The pinned engine differs from the diagnostic contract');
    return text.replace(before, after);
}

function instrument(path) {
    let code = fs.readFileSync(path, 'utf8');
    code = replaceOnce(code, '  let rounds = 0;', '  let rounds = 0;\n  let attempts = 0;');
    code = replaceOnce(code, '  const roll = (i, j) => {', '  const roll = (i, j) => {\n    attempts++;');
    code = replaceOnce(code, '  const timeLeft = () => budgetMs - (Date.now() - t0);', [
        '  const timeLeft = () => opts.diagnosticAttemptCap != null && attempts >= opts.diagnosticAttemptCap',
        '    ? 0 : budgetMs - (Date.now() - t0);',
    ].join('\n'));
    code = replaceOnce(code, 'firstError: STEP_ERRORS.first, ms: Date.now() - t0, rounds,',
        'firstError: STEP_ERRORS.first, attempts, ms: Date.now() - t0, rounds,');
    const isolated = { exports: {} };
    new Function('require', 'module', 'exports', code)(createRequire(path), isolated, isolated.exports);
    return isolated.exports;
}

async function underContention(run) {
    const worker = new Worker(
        "const { parentPort } = require('node:worker_threads'); parentPort.postMessage(true); for (;;) {}",
        { eval: true },
    );
    try {
        await once(worker, 'message');
        return run();
    } finally {
        await worker.terminate();
    }
}

async function measure(job, engine) {
    const results = [];
    const conditions = job.reverse ? [true, false, false, true] : [false, true, true, false];
    const run = (cap, busy) => {
        const call = () => engine.search(job.state, cap === null ? job.budget_ms : 18000, {
            diagnosticAttemptCap: cap,
        });
        return busy ? underContention(call) : call();
    };
    for (const busy of conditions) {
        results.push({ condition: 'wall', busy, result: await run(null, busy) });
    }
    // Replay the two observed extremes, even when they collapse to the same work count.
    const attempts = results.map(item => item.result.attempts);
    const minimum = Math.min(...attempts);
    const maximum = Math.max(...attempts);
    if (!(minimum > 0)) throw new Error('A pinned case could not be searched at the nominal wall budgets');
    for (const [cap, busy] of [[minimum, false], [minimum, true], [maximum, false]]) {
        results.push({ condition: 'fixed', cap, busy, result: await run(cap, busy) });
    }
    return results;
}

async function main(path) {
    const engine = instrument(path);
    const lines = readline.createInterface({ input: process.stdin });
    for await (const line of lines) {
        const job = JSON.parse(line);
        process.stdout.write(JSON.stringify({ id: job.id, runs: await measure(job, engine) }) + '\n');
    }
}

main(process.argv[2]).catch(error => {
    process.stderr.write(String(error.stack || error) + '\n');
    process.exitCode = 1;
});
