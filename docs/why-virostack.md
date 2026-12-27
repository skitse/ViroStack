# Why I started ViroStack

I’m Shiqing Wang, a student working on environmental viromics and the primary maintainer of ViroStack.
I started this project because of a question that comes up long after the first analysis finishes.
When my research question changes, how much of the work I’ve already done can I still use?

## A study six months later

Imagine a student who has spent weeks building a catalog of viruses from soil samples.
Six months later, a collaborator wants to compare a new analysis with the original results.
They need to know which version of the catalog produced those results, whether the underlying
files have changed, and which calculations they can avoid repeating on a shared cluster.

That’s the problem I want ViroStack to solve for other labs as well as my own.
A researcher can [preview what a new run can reuse](usage/recovery.md) and inspect the reasons
for each decision. If a file has changed, a familiar filename alone won’t qualify it for reuse.
If a result can be reused, the new run records where it came from. The original files must stay available.

## What I want an AI assistant to get right

A researcher should be able to ask “Why did my job stop?” without having to learn the scheduler first.
I also want them to decide when to spend more compute. In our [first assistant trials](development/agent-tasks.md),
both models tried to resume an interrupted run when the exercise expected them to ask first.
The wording of the task itself was ambiguous. We published the failures, what we changed, and
which tasks we tried again so others can judge the results.

As a student maintaining this project alongside my research, I have limited access to AI coding tools.
With more access, I’d use these tools to reproduce bug reports, write regression tests, review contributions,
and repeat those assistant trials across models. One example of the work involved is the
[comparison of two proposed fixes for a slow export](https://github.com/skitse/ViroStack/pull/10).
The review checked whether the output stayed identical as well as how much time each proposal saved.

## What still needs testing

ViroStack is in alpha. The [module records](development/evidence.md) describe a two-sample pilot
on real study data for one module. Most modules still have only software checks or synthetic tests.
The question I most want to test over time is whether another lab can return to a study after
several software upgrades and explain exactly which results it kept, which it recomputed, and why.
