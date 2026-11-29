"""Hand-written questions that the assistant must NOT answer.

- out_of_domain: nothing to do with Kubernetes.
- unanswerable: sound like Kubernetes questions but ask about features/objects that do not exist,
  so the documentation cannot contain the answer.
"""

OUT_OF_DOMAIN = [
    "What is the best recipe for banana bread?",
    "Who won the FIFA World Cup in 2014?",
    "How do I change a flat tire on a road bike?",
    "What is the capital of Australia?",
    "Can you write a haiku about autumn leaves?",
    "How many calories are in a boiled egg?",
    "What is the boiling point of ethanol at sea level?",
    "How do I center a div horizontally with CSS flexbox?",
    "What are the main causes of the French Revolution?",
    "How should I prepare for a marathon in twelve weeks?",
    "What is the difference between a violin and a viola?",
    "How do I file a tax extension as a freelancer?",
    "Explain the rules of chess castling.",
    "What is the plot of Pride and Prejudice?",
    "How do I create a pivot table in Excel?",
    "Which planets in the solar system have rings?",
    "How do I train a puppy to stop biting?",
    "What is the syntax for a list comprehension in Python?",
]

UNANSWERABLE = [
    "What is the default port of the Kubernetes Quantum Scheduler plugin?",
    "How do I enable the kubectl teleport subcommand to move a Pod between clusters?",
    "What does the spec.gravityPolicy field of a Deployment control?",
    "Which feature gate turns on the HolographicVolume storage class?",
    "How do I configure the kube-moodring controller to color nodes by health?",
    "What is the maximum value of the Pod spec field timeTravelSeconds?",
    "How does the TelepathicService type route traffic between namespaces?",
    "What are the valid values for the kubelet flag --enable-warp-drive?",
    "How do I install the official Kubernetes blockchain consensus addon KubeLedger?",
    "Which API group contains the DragonSet workload resource?",
    "How do I rotate certificates with the kubeadm certs hypnotize command?",
    "What does the node condition PsychicPressure indicate?",
    "How do I set the sarcasmLevel annotation on an Ingress?",
    "What is the purpose of the ZeroGravityPodAutoscaler?",
    "How does the kube-apiserver flag --quantum-entangled-etcd improve latency?",
    "Which kubectl command lists all CloudUnicorn custom controllers built into Kubernetes?",
]
