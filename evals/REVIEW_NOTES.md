# Review notes: agent spot check of the eval set

**Who checked:** the AI coding agent that built this repository (Claude, working in a coding session on
2026-11-29). **No human has reviewed any question.** The flag in `evals/data/questions.jsonl` is therefore
called `agent_spot_checked`, not `human_reviewed`.

## What was done

- 30 in-domain questions were drawn at random (`random.Random(2026)`: 20 from the test split, 10 from dev).
- For each one the agent read the question, the reference answer, the evidence quote and the gold passage
  line by line and checked: (1) the passage really answers the question, (2) the reference answer is
  correct according to the passage, (3) the question can be understood without seeing the passage,
  (4) the gold chunk ids make sense.
- Verdicts are stored in `evals/data/spot_checks.json` keyed by the source chunk id, so they survive a
  regeneration of the set. Items with an issue were **kept** in the set (removing them after looking at
  them would bias the test split); they are listed below.

## Result: 27 of 30 ok, 3 with an issue

3 of 30 is 10%; with n = 30 the 95% interval for the share of flawed items in the whole set is roughly
2% to 27%, so treat the answer-correctness numbers as carrying at least that much label noise.

### Items with an issue

- `q-0242` (test, `tasks/access-application-cluster/list-all-running-container-images#001`): What jsonpath expression should be used with kubectl to list all container image names from all pods across all namespaces?  
  Reference answer repeats a jsonpath expression that the markdown cleanup damaged: the docs say {.items[*].spec['initContainers', 'containers'][*].image}, the ingested passage lost the square brackets. Ingest bug, not a generator error.
- `q-0170` (test, `concepts/security/security-checklist#000`): What does the checklist say about the sufficiency of checklists for achieving a good security posture?  
  Question is not self-contained ('the checklist' - which one?). The checker model let it through.
- `q-0174` (test, `reference/instrumentation/metrics#031`): What is the stability level and metric type of the apiserver_impersonation_authorization_attempts_total metric?  
  Question and answer are right, but the evidence quote is boilerplate repeated across the metrics reference, so the gold set was 72 chunks. Fixed in generate.py (only neighbours of the source chunk can be gold); the passage also still contains raw HTML <label> tags.

### What the issues led to

- Gold chunk expansion bug (found via `q-0174`): the evidence quote was matched against every chunk of the
  source document, so a boilerplate quote made 72 chunks of one page count as gold. `evals/generate.py` now
  only accepts the direct neighbours of the source chunk (chunks overlap by 40 words). This changed the gold
  set of 9 questions (5 dev, 4 test); all reported numbers were computed after the fix.
- Markdown cleanup damages square-bracket expressions inside inline code (found via `q-0242`) and leaves
  raw HTML tags from the metrics reference page in the text (`q-0174`). Not fixed yet: chunk ids depend on
  the cleanup, so a fix means regenerating the eval set.
- The answerability checker lets some questions through that are not self-contained (`q-0170`).

### Items checked and found ok

- `q-0042` (test): How can you apply a changed pause_image setting in CRI‑O without restarting the service?
- `q-0115` (test): What is the new name for the PriorityLevelConfiguration field `spec.limited.assuredConcurrencyShares` in the flowcontrol.apiserver.k8s.io/v1 API version?
- `q-0202` (test): What Prometheus configuration change restores classic histogram ingestion when dashboards still use classic histogram queries after enabling native histograms?
- `q-0204` (test): What OpenSSL command generates a self‑signed CA certificate and how can you set its validity period?
- `q-0256` (test): How can I verify on an Ubuntu system that I am using the community-owned Kubernetes apt repository?
- `q-0035` (test): When using `kubectl debug node`, where is the node's root filesystem mounted inside the debugging pod?
- `q-0081` (test): Which environment variable does the control plane automatically set to expose the pod index for an indexed Job?
- `q-0247` (test): What security measure must be used between an authenticating proxy and the Kubernetes API server to prevent traffic interception?
- `q-0214` (test): What is the minimum allowed value for the nodeAllocatableUpdatePeriodSeconds field in a CSIDriver specification?
- `q-0218` (test): Is there an API standard that defines whether a Pod is considered sandboxed in Kubernetes?
- `q-0211` (test): What audience does the Kubernetes API server use by default for ServiceAccount tokens if the --service-account-issuer flag is set but --api-audiences is not provided?
- `q-0277` (test): When using curl to directly access the Kubernetes API server without kubectl proxy, which flag is shown in the example to bypass certificate verification? — Correct. Wording 'shown in the example' is borderline deictic but the question names the scenario.
- `q-0199` (test): When merging kubeconfig files, which source has the highest priority for determining the cluster's server address?
- `q-0290` (test): Which tools can automatically generate AppArmor profile rules by monitoring an application's activity?
- `q-0232` (test): If a Job's successPolicy specifies both succeededIndexes and succeededCount, when does the job controller mark the Job as succeeded?
- `q-0087` (test): What is the recommended practice for using the warn mode when you want workload authors to adjust their pods to meet the desired security level?
- `q-0003` (test): Do mutating admission webhooks run in a consistent order during the admission process?
- `q-0234` (dev): In a Kubernetes canary deployment, which label is used to distinguish the stable and canary Pods?
- `q-0034` (dev): When does Kubernetes stop serving a beta API version and require use of the replacement API version?
- `q-0045` (dev): Where can you find the published reference documentation for Kubernetes Configuration APIs?
- `q-0114` (dev): Since when has the kubernetes.io analytics dashboard been collecting data using Google Analytics 4?
- `q-0041` (dev): Can admission controllers block read operations such as get, watch, or list on Kubernetes objects?
- `q-0169` (dev): Which kubectl command can be used to list nodes and show whether each node has swap provisioned according to Node Feature Discovery?
- `q-0005` (dev): What component does the kubelet rely on to periodically poll the container runtime for container state changes?
- `q-0262` (dev): What default Unix permission bits are applied to an emptyDir volume directory if the emptyDir.mode field is not specified?
- `q-0184` (dev): What happens to common configuration when multiple docker-compose files are provided to kompose convert?
- `q-0258` (dev): What feature gate must be enabled to replace the etcd allocator with IPAddress and ServiceCIDR objects for Service IP allocation?

## Not checked

- The other 265 in-domain questions.
- The 34 out-of-domain / unanswerable questions were written by the agent by hand, but nobody verified
  that the 16 'unanswerable' ones are truly absent from all 6,807 chunks of the corpus.
