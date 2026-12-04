# OutcomeServe 海报讲稿

与 `docs/poster/poster.pdf`（#22）和 #21 的报告一致。英文为讲的内容，中文为提示。

## 30 秒版

> Imagine an AI agent places an order, and crashes before it writes down that the order went through. When it comes back, should it order again? Retry, and you may charge the customer twice. Skip, and you may lose the order.
>
> OutcomeServe asks the tool what happened, using a stable ID. If the tool can't tell us, the system abstains: it stops by rule, instead of guessing. In every fault we tested, it had zero duplicate effects. The price is a 25 to 32 percent slowdown when nothing crashes, and we measured when that is worth paying.

## 13 分钟完整版

约 1,560 词。按每分钟 120 词（含指图的停顿）约 13 分钟。方括号里是建议的开始时间，超时可先压缩第 4 节和第 6 节最后一段。

### 1. 开场 [0:00]（指标题）

> Hi, we are Team 33, and this is OutcomeServe: crash-consistent recovery for long-horizon agentic LLM serving.
>
> Here is the question behind it. An LLM agent is in the middle of a long task. It has called a tool that changes the real world, and then something crashes. When we recover, can we finish the task without doing anything twice, and without throwing away all the work the model already did? And when we can't be sure, what should the system do?
>
> I'll walk through the problem, our protocol, and then three research questions: is it correct, how much time does it save on a real GPU, and what does it cost when nothing crashes.

### 2. Motivation [1:00]（指左上 A、B、C 三栏）

> Start with panel A. The agent asks the tool service to decrement an item's inventory by two. The tool service commits. Then the agent crashes before it writes down the result. So after the crash, nobody on the agent's side knows: did it happen?
>
> Panel B shows why the usual answers fail. Full restart starts the task over, so it repeats every earlier effect. Retry resends this call, so it may apply it twice. A checkpoint remembers which steps finished, but not the call that was still in flight. And there is a second loss: if the inference process dies, the KV cache is gone, and with it the model's context.
>
> Panel C is our answer. We ask the tool about the same operation ID. Committed: reuse the stored result. Not committed: submit it once. Unknown: abstain. Then we replay the committed tokens to the model. So OutcomeServe recovers both halves together: the outcome of every tool call, and the model context.

### 3. Protocol [2:20]（指右上 A 的流程图和 F1–F4）

> Here is one step in detail. The model generates a tool call. Before we send it, we PREPARE: we write a durable record with a stable operation ID, the call, and the exact tokens. Then the tool executes, and it stores the effect together with that ID in one atomic transaction. Finally we COMMIT: the result and the full token context go into the log together.
>
> The red lines are the four places a crash can land.
>
> F1, during generation, before anything was prepared. Nothing external happened, so we discard the partial output and regenerate from the committed prefix.
>
> F2 and F3 are the hard ones: a call was prepared, and maybe sent. So we query the tool with the same operation ID. Not committed means it never took effect, so we submit it once. Committed means it did, so we reuse the stored result and never call again. And if the tool can't answer, the outcome is unknown, and we abstain.
>
> F4, after the context commit: the step is done, so we just continue with the next step.
>
> One detail matters for the model side. The committed prefix is stored as exact token IDs, so we never re-tokenize text on recovery.

### 4. System [4:00]（指右上 B 的架构图）

> Panel B shows the system. The key design choice is that the tool service, the durable log and the runner all survive the loss of the vLLM worker. The worker only holds a disposable KV cache.
>
> A supervisor injects faults with SIGKILL, starts a cold replacement worker, and records telemetry. It also advances an owner epoch for each new runner, and the log and the tool service reject writes from older epochs, so a stale runner can't sneak in a write.
>
> The recovering runner does the reconcile, replay and abstain logic. And on the right, independent oracles read both the log and the tool state, so no method is judged by its own success signal.

### 5. Abstain [4:55]（指 Guarantees 栏的 Abstain 一行）

> I want to spend a minute on abstain, because the word comes from other work.
>
> Recent papers, such as Luo et al. and AgentAbstain, ask whether the *model* knows when to stop acting. Our abstention is different: it is the *recovery system* that stops, by a fixed rule, with no model judgment.
>
> Here is the case. Our third tool is a supplier API that cannot be queried. If we crash after sending it a request, retrying might send it twice, and skipping might never send it. Nothing in durable state can tell us which. So we write a durable halt to the log. The task is safe, but unfinished, and it stays halted across restarts.
>
> That is our invariant: each completed step appears once in the committed context and matches one tool outcome; no non-idempotent effect is applied twice; and nothing happens after a halt.

### 6. RQ1：正确性 [6:05]（指右栏 RQ1 的格子图和表）

> RQ1 asks: is it correct at every fault boundary?
>
> We ran 558 runs on a CPU with scripted traces, so this part has no model. There are three tools: a decrement, which is not idempotent; a reorder-level write, which is idempotent; and the unqueryable supplier API. We crash at each boundary you see on the bottom, including a lost acknowledgment and a second crash during recovery. That gives 62 fault cells, each run with three task lengths and three seeds.
>
> We compare against three simplified baselines, each missing part of the protocol: full restart, naive retry, and a transcript checkpoint.
>
> How to read the grid: a check means all nine runs were correct, a cross means duplicate effects, and an exclamation mark means a missed abstention. The black bars mark the cells where the right answer is to stop.
>
> OutcomeServe is correct in all 153 runs: 126 completed, and 27 safely abstained, exactly at the bars, with zero duplicate effects. The baselines were unsafe in 126, 63 and 45 of 135 runs, and none of them ever abstained when it was required.
>
> Two points on interpretation. First, these are mechanism baselines, not a controlled ablation, but they show which window each mechanism closes: only reconciliation under a stable ID closed the window between a tool commit and its acknowledgment, and only abstention handled the unqueryable tool. Second, abstention has a cost: in 9 of the 27 halts, the call had in fact never been sent, but no runner could prove that from durable state.
>
> Every cell is all or nothing because the scripts are deterministic. So this is a test of mechanisms, not an estimate of failure rates.

### 7. RQ2：GPU 恢复时间 [8:25]（指左下 RQ2 的图和表）

> RQ2 moves to a real GPU: one RTX 5090 running vLLM with Qwen3-4B. The task has 20 steps, with a committed prefix of 2K, 8K or 16K tokens. The model generates every call, constrained to the scripted request. We kill the inference process at 10, 50 or 90 percent progress, and compare OutcomeServe against full restart on the same seed, back to back: 180 pairs with a kill.
>
> Plot (a) is the time saved, from the fault to verified completion. The later the fault, the bigger the win: resume finished 1.7 to 22.9 seconds sooner at 50 or 90 percent progress. But at 10 percent it is 0.9 to 5.1 seconds slower, because there is little work to save and we still pay our logging. Every confidence interval in the table excludes zero.
>
> Panel (c) shows where the time goes, for one example pair at 16K and 90 percent. Both methods first wait about 20 seconds for a cold worker. Then the difference: restart repeats all 20 steps, about 27 seconds. OutcomeServe re-prefills the committed prefix and has only two steps left, about 4 seconds. Re-prefill plus one decode step takes only 0.4 to 1.5 seconds across all cells.
>
> So the replacement worker dominates recovery. In our preliminary test, when only the runner crashed and the worker stayed alive, resume took 81 milliseconds with prefix caching. A warm standby worker would remove most of that 20-second wait, for both methods.

### 8. RQ3：代价 [10:25]（指右下 RQ3 的两张图）

> RQ3 is the honest part: what does durability cost when nothing crashes?
>
> In 60 fault-free pairs, OutcomeServe was 1.6, 4.4 and 7.9 seconds slower at 2K, 8K and 16K. That is 25 to 32 percent, far above the 5 percent target we set in our proposal.
>
> Plot (b) turns that into a break-even. With probability q of one fault per task, we save on average only when q exceeds H over H plus S. That means 29 to 37 percent of tasks must fail late, or 55 to 65 percent must fail midway. At 10 percent progress, resume never pays off.
>
> So today, OutcomeServe buys correctness at every fault point we tested, and buys time only when faults are frequent and late.

### 9. Analysis 与总结 [11:25]（指底部一栏）

> Why is the overhead so high? We fit a cost model, shown on the bottom left. Our first version missed, with a mean error of 2.38 seconds. The second version charges about 19 milliseconds plus 22 microseconds per committed token on every step, fit only to fault-free runs. It predicts the time saved within 0.4 seconds on average. That revision was post hoc, so it is not a blind test.
>
> It points to costs that grow with the prefix: each commit writes the full prefix, and each append reloads the task's stored records. We haven't timed them separately. If we logged only each step's new tokens, the model predicts the overhead at 16K would drop from 7.9 to about 0.4 seconds. That is our next step, along with component timing and a warm standby.
>
> On limits: one GPU, one 4B model, worker kills only, one task at a time, and simple baselines. So this is not a general guarantee.
>
> To sum up: reconciling or abstaining left zero duplicates in every fault we tested, and we measured exactly what that safety costs. Thank you, and we're happy to take questions.

## Q&A：abstain

**1. Why not ask the LLM whether to stop?**
> The missing fact is in the tool service, not in the prompt. The model would only be guessing.

**2. Isn't stopping the easy way to be safe?**
> If we always stopped, we would fail the 126 runs that had to complete. We finished all 126 and stopped only in the 27 required cases. It does cost completion: in 9 of those 27 the call had never been sent, but nothing durable could prove that.

**3. How does this relate to AgentAbstain?**
> They test whether a model refuses or asks when it should not act. Ours is a system halt after a crash, recorded in the log. We borrow the idea, not their definition, and our 153 of 153 is not comparable with their scores.

**4. What happens after it stops?**
> It stays stopped across restarts. An operator has to resolve it, and we have not built that workflow.

**5. Did abstention run on the GPU?**
> No. All 480 GPU runs completed. The abstention evidence is from the CPU fault matrix.

**6. What if the query just times out?**
> If the query can't reach the tool service, the outcome counts as unknown, so it stops. The client we have doesn't retry the query, so a brief outage can stop a task. Retrying the query would be a clear improvement.

## Q&A：其他

**7. How is this different from Temporal?**
> The core ideas, idempotency keys and durable intent, are established, and we say so. We combine them with an outcome query, a durable stop, and exact model tokens stored with each result, and we measure correctness and cost together. We did not benchmark against Temporal.

**8. A 30 percent overhead is a lot. Who would use it?**
> Anyone for whom a duplicate payment costs more than a few seconds. On speed alone, our own numbers say most workloads should not use this prototype yet.

**9. Why is every cell all or nothing?**
> The scripts and crash points are deterministic. The nine runs vary length and seed, to show the verdict does not depend on them.

**10. Why is prefix caching off?**
> The cache dies with the worker, so it cannot help in this fault. It matters when only the runner crashes: 81 versus 633 milliseconds in our spike.

**11. Is your cost model validated?**
> Partly. No one-fault timing from the matrix entered the fit, but we revised the structure after version one missed, so it is not a blind test. Its mean error is 0.4 seconds for the time saved after the fault, and 0.56 seconds for the whole task.

**12. Why only one GPU and a small model?**
> That is our hardware limit. A warm standby would remove most of the 20-second wait for both methods.

**13. What did each of you do?**
> I built the recovering runner and the cost model, and made the poster. Lordphone built the GPU supervisor and ran the GPU experiments. Victoria built the log, the tool service, the oracles and the analysis, and wrote the report.
