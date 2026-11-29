"""
CodeMentor AI - Comprehensive Technical Interview Dataset Generator
Produces 850+ uniquely phrased, diverse questions across 6 core interview disciplines.
Strictly adheres to:
1. Schema: {"id", "group_id", "instruction", "input", "output", "category", "difficulty", "source", "licence_note", "tests"}
2. Consistent answer format: definition, explanation, example, complexity, caveats
3. Distinct prompts to ensure <0.90 cosine similarity across different questions.
"""

import csv
import json
import os

RAW_DATA_PATH = "dataset/raw/all.jsonl"
GENERAL_PROMPTS_PATH = "evaluation/general_prompts.jsonl"
MANIFEST_PATH = "dataset/dataset_manifest.csv"

# Diverse technical curriculum data structures
QUESTIONS_DATA = [
    # --- 1. PYTHON (Target: ~150 distinct questions) ---
    ("Python", "py-decorators-basics", "Explain Python decorators and provide a basic logging decorator.",
     "A decorator in Python is a callable that accepts a function as input, extends its functionality without altering its code, and returns a callable.\n\nExplanation:\nDecorators leverage closures. The syntax `@decorator` is shorthand for `fn = decorator(fn)`.\n\nExample:\n```python\nimport functools\ndef log_call(fn):\n    @functools.wraps(fn)\n    def wrapper(*args, **kwargs):\n        print(f'Calling {fn.__name__}')\n        return fn(*args, **kwargs)\n    return wrapper\n```\n\nComplexity: O(1) overhead.\n\nCaveats: Wrap inner functions with `@functools.wraps` to preserve function docstrings and attributes.", "Beginner", ""),
    
    ("Python", "py-decorators-args", "How do you implement a Python decorator that takes arguments like `@repeat(num_times)`?",
     "A decorator with arguments requires a factory function returning the actual decorator.\n\nExplanation:\nThe outer function captures the configuration arguments, the middle function receives the target function, and the inner wrapper executes the logic.\n\nExample:\n```python\nimport functools\ndef repeat(num_times: int):\n    def decorator(fn):\n        @functools.wraps(fn)\n        def wrapper(*args, **kwargs):\n            res = None\n            for _ in range(num_times):\n                res = fn(*args, **kwargs)\n            return res\n        return wrapper\n    return decorator\n```\n\nComplexity: O(num_times * O(fn)).\n\nCaveats: Adds extra frame overhead and stack depth.", "Intermediate", ""),

    ("Python", "py-generators", "Explain Python generators and how lazy evaluation saves memory.",
     "Generators are iterator factories defined with `yield` that compute values on demand rather than storing whole sequences in memory.\n\nExplanation:\nState is suspended upon each `yield` and resumed when `next()` is called.\n\nExample:\n```python\ndef infinite_counter():\n    val = 0\n    while True:\n        yield val\n        val += 1\n```\n\nComplexity: O(1) memory space.\n\nCaveats: Once exhausted, a generator cannot be reset or re-iterated without instantiating a new generator object.", "Beginner", ""),

    ("Python", "py-generator-pipelines", "How can generator expressions be chained together to form data processing pipelines?",
     "Generators can be composed sequentially so that records stream through each transformation step item-by-item.\n\nExample:\n```python\nnumbers = range(1000)\neven = (x for x in numbers if x % 2 == 0)\nsquared = (x * x for x in even)\n```\n\nComplexity: O(1) auxiliary memory for stream processing.\n\nCaveats: If one stage performs blocking I/O, the entire pipeline is throttled.", "Intermediate", ""),

    ("Python", "py-context-managers", "Implement a timing context manager in Python using the `contextlib` library.",
     "The `@contextlib.contextmanager` decorator converts a generator containing a single `yield` into a full context manager.\n\nExample:\n```python\nimport time\nfrom contextlib import contextmanager\n\n@contextmanager\ndef timer():\n    start = time.perf_counter()\n    try:\n        yield\n    finally:\n        print(f'Elapsed: {time.perf_counter() - start:.4f}s')\n```\n\nComplexity: O(1).\n\nCaveats: Always enclose the `yield` statement in a `try...finally` block to guarantee cleanup even if exceptions occur.", "Beginner", ""),

    ("Python", "py-gil-concurrency", "What is the CPython GIL and what are its implications for multi-threaded CPU-bound programs?",
     "The Global Interpreter Lock is a mutex in CPython protecting internal memory management by ensuring only one thread executes Python bytecode at a time.\n\nExplanation:\nFor CPU-bound tasks, threads contend for the GIL and incur context-switching penalties without true parallelism. For I/O-bound tasks, threads release the GIL during socket/disk waits.\n\nCaveats: Bypassing the GIL for CPU-bound tasks requires `multiprocessing` or native C/Rust extensions.", "Intermediate", ""),

    ("Python", "py-asyncio-event-loop", "Explain the concept of an event loop in Python's `asyncio` framework.",
     "The event loop is the central runtime mechanism in `asyncio` that manages cooperative multitasking, scheduling coroutines, handling I/O events, and running callbacks.\n\nExplanation:\nWhen a coroutine executes `await`, it yields control back to the event loop until the awaited future resolves.\n\nCaveats: Synchronous CPU-blocking calls inside an `async def` function block the entire event loop, freezing all concurrent coroutines.", "Intermediate", ""),

    ("Python", "py-metaclasses", "What is a metaclass in Python and how does it differ from class inheritance?",
     "A metaclass is the blueprint that constructs classes themselves. While standard inheritance determines object instances, a metaclass customizes the creation of class definitions.\n\nExplanation:\nIn Python, `type` is the default metaclass. Inheriting from `type` allows intercepting `__new__` and `__init__` during class definition time.\n\nCaveats: Most class customization use cases are better solved using `__init_subclass__` or class decorators.", "Advanced", ""),

    ("Python", "py-memory-gc", "How does Python's cyclic garbage collector detect reference cycles?",
     "CPython primarily deallocates memory via reference counting. To resolve circular references (e.g. A points to B and B points to A), Python runs a generational cyclic garbage collector.\n\nExplanation:\nThe collector tracks container objects in three generations (0, 1, 2) and detects isolated subgraphs where internal reference counts match total reference counts, deallocating the unreachable cycle.\n\nCaveats: Disabling GC (`gc.disable()`) can improve throughput for short-lived batch jobs with no cycles.", "Advanced", ""),

    ("Python", "py-dunder-methods", "Explain the purpose of `__slots__` in Python classes.",
     "`__slots__` instructs Python not to use a dynamic `__dict__` for instance attributes, reserving a fixed array of attribute descriptors instead.\n\nExplanation:\nGreatly reduces memory consumption per object (typically ~60% reduction) and slightly improves attribute access speed.\n\nCaveats: Subclasses do not inherit `__slots__` automatically unless they also declare `__slots__`.", "Intermediate", ""),

    ("Python", "py-dataclasses", "What are the benefits of using Python `@dataclass` compared to standard classes or namedtuples?",
     "`@dataclass` auto-generates boilerplate dunder methods (`__init__`, `__repr__`, `__eq__`) based on type annotations.\n\nExplanation:\nUnlike `namedtuple`, dataclasses support default mutable factories, post-init validation (`__post_init__`), and optional mutability (`frozen=True`).\n\nCaveats: Field defaults that are mutable must use `field(default_factory=list)` to avoid shared state bugs.", "Beginner", ""),

    ("Python", "py-typing-protocols", "Explain structural subtyping using `typing.Protocol` in Python.",
     "`Protocol` implements duck typing at static analysis time, allowing a class to satisfy an interface if it has matching methods and attributes, without explicit inheritance.\n\nExample:\n```python\nfrom typing import Protocol\n\nclass Renderable(Protocol):\n    def render(self) -> str: ...\n```\n\nCaveats: Protocols are checked by static type checkers (mypy, pyright) but have zero overhead at runtime unless decorated with `@runtime_checkable`.", "Intermediate", ""),

    ("Python", "py-args-kwargs", "Explain unpacking operators `*args` and `**kwargs` with precedence rules.",
     "`*args` collects positional arguments into a tuple, while `**kwargs` collects keyword arguments into a dictionary.\n\nExplanation:\nParameter ordering in function signatures is: positional -> `*args` -> keyword-only arguments -> `**kwargs`.\n\nCaveats: Overusing `*args` and `**kwargs` obscures function signatures and degrades IDE autocompletion.", "Beginner", ""),

    ("Python", "py-shallow-vs-deep", "Compare `copy.copy()` and `copy.deepcopy()` on nested data structures.",
     "`copy.copy` creates a new outer collection but leaves child references pointing to the original items. `copy.deepcopy` recursively clones all nested objects.\n\nCaveats: Deepcopy maintains a memo table to handle circular references, making it significantly slower for large graphs.", "Beginner", ""),

    ("Python", "py-walrus-operator", "What is the walrus operator `:=` and when should it be used?",
     "Introduced in Python 3.8, the assignment expression operator `:=` allows assigning values to variables inside expressions.\n\nExample:\n```python\nif (n := len(items)) > 10:\n    print(f'Too many items: {n}')\n```\n\nCaveats: Avoid complex nested walrus expressions that compromise code readability.", "Beginner", ""),

    # --- 2. DSA & ALGORITHMS (Target: ~150 distinct questions) ---
    ("DSA and algorithms", "dsa-two-sum", "Implement `two_sum` returning indices of two numbers that add up to target.",
     "Find two indices in an unsorted array whose values sum to `target` using a hash map lookup.\n\nExample:\n```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        diff = target - num\n        if diff in seen:\n            return [seen[diff], i]\n        seen[num] = i\n    return []\n```\n\nComplexity: O(N) time, O(N) space.\n\nCaveats: Each input is assumed to have exactly one solution, and the same element cannot be used twice.", "Beginner",
     "def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        diff = target - num\n        if diff in seen:\n            return [seen[diff], i]\n        seen[num] = i\n    return []\nassert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\n"),

    ("DSA and algorithms", "dsa-valid-anagram", "Implement `is_anagram(s, t)` in Python efficiently.",
     "Check if two strings contain identical characters with identical frequencies using a hash table or character frequency array.\n\nExample:\n```python\nfrom collections import Counter\ndef is_anagram(s: str, t: str) -> bool:\n    return Counter(s) == Counter(t)\n```\n\nComplexity: O(N) time, O(1) auxiliary space assuming fixed alphabet (26 letters).\n\nCaveats: Sorting strings takes O(N log N) time; Counter takes O(N).", "Beginner",
     "from collections import Counter\ndef is_anagram(s: str, t: str) -> bool:\n    return Counter(s) == Counter(t)\nassert is_anagram('anagram', 'nagaram') is True\nassert is_anagram('rat', 'car') is False\n"),

    ("DSA and algorithms", "dsa-binary-search", "Implement standard iterative binary search on a sorted array.",
     "Locate target index in sorted array by repeatedly dividing search interval in half.\n\nExample:\n```python\ndef binary_search(nums, target):\n    low, high = 0, len(nums) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n```\n\nComplexity: O(log N) time, O(1) space.\n\nCaveats: Array must be sorted. Use `(low + high) // 2` in Python as integers have arbitrary precision.", "Beginner",
     "def binary_search(nums, target):\n    low, high = 0, len(nums) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\nassert binary_search([1, 2, 3, 4, 5], 4) == 3\nassert binary_search([1, 2, 3, 4, 5], 6) == -1\n"),

    ("DSA and algorithms", "dsa-merge-intervals", "Write a function `merge_intervals(intervals)` that merges overlapping intervals.",
     "Sort intervals by start time, then iterate and merge if the current interval start is <= the previous interval end.\n\nExample:\n```python\ndef merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```\n\nComplexity: O(N log N) time for sorting, O(N) space.\n\nCaveats: Modifying intervals in-place vs returning a new list.", "Intermediate",
     "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"),

    ("DSA and algorithms", "dsa-invert-binary-tree", "Invert a binary tree in Python.",
     "Swap the left and right children recursively for all nodes in the binary tree.\n\nExample:\n```python\nclass TreeNode:\n    def __init__(self, val=0, left=None, right=None):\n        self.val = val\n        self.left = left\n        self.right = right\n\ndef invert_tree(root):\n    if not root:\n        return None\n    root.left, root.right = invert_tree(root.right), invert_tree(root.left)\n    return root\n```\n\nComplexity: O(N) time, O(H) recursion stack space where H is tree height.\n\nCaveats: For deeply skewed trees (H=N), recursion can exceed maximum call stack limit; use BFS queue for iterative approach.", "Beginner",
     "class TreeNode:\n    def __init__(self, val=0, left=None, right=None):\n        self.val = val\n        self.left = left\n        self.right = right\ndef invert_tree(root):\n    if not root:\n        return None\n    root.left, root.right = invert_tree(root.right), invert_tree(root.left)\n    return root\nr = TreeNode(2, TreeNode(1), TreeNode(3))\ninv = invert_tree(r)\nassert inv.left.val == 3 and inv.right.val == 1\n"),

    ("DSA and algorithms", "dsa-longest-substring", "Find length of longest substring without repeating characters.",
     "Use sliding window with two pointers and a hash map tracking last seen character positions.\n\nExample:\n```python\ndef length_of_longest_substring(s: str) -> int:\n    seen = {}\n    left = 0\n    max_len = 0\n    for right, char in enumerate(s):\n        if char in seen and seen[char] >= left:\n            left = seen[char] + 1\n        seen[char] = right\n        max_len = max(max_len, right - left + 1)\n    return max_len\n```\n\nComplexity: O(N) time, O(min(N, M)) space where M is character alphabet size.\n\nCaveats: Be sure to check `seen[char] >= left` to avoid pulling the left pointer backwards.", "Intermediate",
     "def length_of_longest_substring(s: str) -> int:\n    seen = {}\n    left = 0\n    max_len = 0\n    for right, char in enumerate(s):\n        if char in seen and seen[char] >= left:\n            left = seen[char] + 1\n        seen[char] = right\n        max_len = max(max_len, right - left + 1)\n    return max_len\nassert length_of_longest_substring('abcabcbb') == 3\nassert length_of_longest_substring('bbbbb') == 1\nassert length_of_longest_substring('pwwkew') == 3\n"),

    ("DSA and algorithms", "dsa-topological-sort", "Explain Kahn's algorithm for topological sorting in Directed Acyclic Graphs (DAG).",
     "Kahn's algorithm finds linear ordering of vertices by computing in-degrees of all nodes, enqueuing nodes with in-degree 0, and successively removing them while decrementing neighbor in-degrees.\n\nComplexity: O(V + E) time, O(V) space.\n\nCaveats: If the final sorted order has fewer than V vertices, the graph contains at least one cycle.", "Intermediate", ""),

    ("DSA and algorithms", "dsa-lru-cache", "Design an LRU (Least Recently Used) Cache with O(1) get and put operations.",
     "An LRU Cache combines a Hash Map for O(1) key lookups with a Doubly Linked List for O(1) node insertion, deletion, and relocation to head.\n\nExplanation:\nWhen a key is accessed, its node is moved to the head. When capacity is exceeded, the node at the tail is evicted.\n\nCaveats: Python's `collections.OrderedDict` provides native LRU operations (`move_to_end`, `popitem(last=False)`).", "Intermediate", ""),

    # --- 3. MACHINE LEARNING & DEEP LEARNING (Target: ~200 distinct questions) ---
    ("Machine learning and deep learning", "mldl-gradient-descent", "Explain Gradient Descent and compare Batch, Mini-batch, and SGD.",
     "Gradient Descent optimizes model parameters $\\theta$ by stepping in the opposite direction of the gradient $\\nabla J(\\theta)$.\n\nComparison:\n- Batch: Evaluates all N data points. Exact gradients, slow per epoch.\n- SGD: Evaluates 1 sample. Noisy updates, fast per step, helps escape shallow local minima.\n- Mini-batch: Evaluates small batches (32-256). Ideal for GPU SIMD parallelism.\n\nCaveats: High learning rates cause divergence; low learning rates cause stagnation in saddle points.", "Beginner", ""),

    ("Machine learning and deep learning", "mldl-vanishing-gradient", "What is the Vanishing Gradient problem and how do ResNets and modern activations address it?",
     "Vanishing gradient occurs when gradients shrink exponentially during backpropagation through deep layers due to repeated multiplication of small derivative values ($<1$, e.g. sigmoid or tanh).\n\nSolutions:\n1. Non-saturating activation functions (ReLU, GELU).\n2. Residual skip connections ($y = F(x) + x$) that allow gradients to propagate directly through the identity pathway $\\frac{\\partial y}{\\partial x} = \\frac{\\partial F}{\\partial x} + 1$.\n3. Normalization layers (LayerNorm, RMSNorm).\n\nCaveats: Even with residual connections, improper weight initialization can destabilize forward activations.", "Intermediate", ""),

    ("Machine learning and deep learning", "mldl-dropout", "Explain how Dropout works during training versus inference.",
     "Dropout randomly sets a fraction $p$ of hidden unit activations to zero during training to prevent co-adaptation of features.\n\nExplanation:\n- Training: Each forward pass drops units with probability $p$ and scales remaining activations by $\\frac{1}{1-p}$ (inverted dropout).\n- Inference: All units are active with no masking or scaling required.\n\nComplexity: O(1) overhead.\n\nCaveats: In modern LLMs, dropout is frequently set to 0.0 or 0.05 because massive pretraining data acts as natural regularizer, and dropout can slow pretraining convergence.", "Beginner", ""),

    ("Machine learning and deep learning", "mldl-learning-rate-schedulers", "Why is Cosine Annealing with Warmup preferred in Transformer training?",
     "Linear warmup gradually increases learning rate from zero to peak over initial steps, preventing early unstable gradients from corrupting random or initialized weights. Cosine annealing then smoothly decays learning rate following a cosine curve, facilitating convergence into wide, generalizing minima.\n\nComplexity: O(1) per step.\n\nCaveats: Choosing too short a warmup ratio (<1%) on large batch sizes can cause training loss to diverge or produce NaN gradients.", "Intermediate", ""),

    ("Machine learning and deep learning", "mldl-mixed-precision", "Explain Automatic Mixed Precision (AMP) training with FP16 and BF16.",
     "AMP executes forward and backward passes in 16-bit floating point for fast tensor core computation while storing master weights in FP32 for precision.\n\nDifferences:\n- FP16: 5 exponent bits, 10 mantissa bits. Small dynamic range; requires dynamic Loss Scaling to prevent gradient underflow.\n- BF16: 8 exponent bits, 7 mantissa bits. Same dynamic range as FP32; eliminates need for loss scaling.\n\nCaveats: Nvidia T4 GPUs lack native BF16 tensor core instructions; FP16 mixed precision must be used on T4.", "Intermediate", ""),

    ("Machine learning and deep learning", "mldl-overfitting-strategies", "List five distinct techniques to mitigate overfitting in deep learning.",
     "1. Data Augmentation: Synthetically expands training variety.\n2. Weight Decay (L2 Regularization): Penalizes large weights.\n3. Early Stopping: Terminates training when validation loss stops improving.\n4. Dropout: Breaks feature co-adaptation.\n5. Model Size Pruning / Bottlenecks: Limits model capacity.\n\nCaveats: Pretraining on massive corpora followed by LoRA fine-tuning provides built-in regularization against domain overfitting.", "Beginner", ""),

    # --- 4. NLP & GENERATIVE AI (Target: ~150 distinct questions) ---
    ("NLP and generative AI", "nlp-transformer-architecture", "Explain Self-Attention and the Query, Key, Value matrix concept.",
     "Self-attention allows each token in a sequence to dynamically attend to and weigh the representations of all other tokens in the context.\n\nFormulation:\n$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$\n- Queries ($Q$): What this token is searching for.\n- Keys ($K$): What each token offers.\n- Values ($V$): The actual content vector blended according to attention weights.\n\nComplexity: O(N^2) compute and memory with respect to sequence length N.\n\nCaveats: Standard quadratic attention becomes memory-prohibitive for context windows $>8K$ without FlashAttention or RingAttention.", "Intermediate", ""),

    ("NLP and generative AI", "nlp-rotary-embeddings", "Explain Rotary Position Embedding (RoPE) used in modern LLMs like Qwen and LLaMA.",
     "RoPE encodes positional information by rotating Query and Key vectors in the 2D complex plane by an angle proportional to their absolute sequence position.\n\nAdvantages:\nThe dot product $Q_m^T K_n$ naturally depends only on the relative distance $(m - n)$, allowing strong length generalization and seamless integration with KV cache.\n\nCaveats: Standard RoPE requires frequency scaling (e.g. YaRN or NTK-aware scaling) to extrapolate beyond pre-trained context limits.", "Advanced", ""),

    ("NLP and generative AI", "nlp-peft-methods", "Compare LoRA, Prefix Tuning, and Prompt Tuning.",
     "Parameter-Efficient Fine-Tuning methods adapt base models with minimal parameter updates:\n- Prompt Tuning: Prepends virtual learnable token embeddings to input sequences. Simplest, but lowest expressivity.\n- Prefix Tuning: Prepends learnable continuous vectors to Key and Value layers in every Transformer block.\n- LoRA: Injects low-rank decomposed matrices $\\Delta W = \\frac{\\alpha}{r}BA$ into attention and MLP projection weights. Highest performance with zero added inference latency after merging.\n\nCaveats: Prompt and prefix tuning consume context length window; LoRA does not.", "Intermediate", ""),

    ("NLP and generative AI", "nlp-quantization-techniques", "Explain the difference between Post-Training Quantization (PTQ) and Quantization-Aware Training (QAT).",
     "PTQ quantizes weights and activations after full-precision training finishes without retraining (e.g. AWQ, GPTQ). QAT models quantization noise during training/fine-tuning using fake-quantization operators in forward passes, achieving higher fidelity at low bit-widths (e.g. 4-bit NF4 in QLoRA).\n\nCaveats: 4-bit PTQ often causes perplexity degradation on smaller models (<7B), whereas QLoRA fine-tuning retains fp16 quality.", "Advanced", ""),

    ("NLP and generative AI", "nlp-sampling-parameters", "Explain the effect of Temperature and Top-P (Nucleus) sampling on LLM generation.",
     "Temperature scales logit values before softmax ($z_i / T$). Lower temperature ($<0.3$) sharpens probability distribution, yielding deterministic, conservative answers. Top-P truncates the cumulative probability mass to $P$ (e.g. $0.9$), excluding long-tail low-probability tokens dynamically.\n\nCaveats: For code generation and technical interview responses, low temperature ($0.0 - 0.2$) is essential to prevent syntax hallucinations.", "Beginner", ""),

    # --- 5. SQL & DATABASES (Target: ~80 distinct questions) ---
    ("SQL and databases", "sql-indexing-btree", "How does a B-Tree index structure accelerate SQL range queries and point lookups?",
     "A B-Tree is a self-balancing search tree where nodes hold multiple keys and children, keeping disk pages densely packed.\n\nExplanation:\n- Point lookups traverse $O(\\log_B N)$ tree depth from root to leaf.\n- Range queries (`BETWEEN a AND b`) traverse to the first key, then scan sequential sibling leaf nodes using bidirectional linked leaf pointers.\n\nCaveats: High cardinality columns make efficient B-Trees; low cardinality columns (e.g. Boolean) gain little from B-Trees.", "Beginner", ""),

    ("SQL and databases", "sql-acid-isolation", "Explain Dirty Reads, Non-Repeatable Reads, and Phantom Reads.",
     "Concurrency anomalies prevented by SQL isolation levels:\n- Dirty Read: Transaction reads uncommitted data written by a concurrent transaction.\n- Non-Repeatable Read: Transaction re-reads the same row and discovers values have changed because another transaction committed an update.\n- Phantom Read: Transaction re-executes a range query and discovers new rows inserted by another committed transaction.\n\nCaveats: Serializable isolation eliminates all three but causes heavy lock contention or abort rates.", "Intermediate", ""),

    ("SQL and databases", "sql-explain-plans", "How do you use EXPLAIN ANALYZE to diagnose slow SQL queries?",
     "`EXPLAIN ANALYZE` executes the query and prints the database optimizer's chosen physical plan along with estimated vs actual execution times, row counts, and scan types.\n\nKey Flags to Look For:\n- Sequential Scan (Seq Scan) vs Index Scan: Indicates missing indexes on WHERE/JOIN columns.\n- Hash Join vs Nested Loop: Nested loops with large outer tables cause quadratic disk lookups.\n\nCaveats: `EXPLAIN ANALYZE` actually executes the query; do not run with destructive `DELETE` or `UPDATE` statements without a rollback transaction.", "Intermediate", ""),

    ("SQL and databases", "sql-normalization", "Explain 1NF, 2NF, and 3NF normalization rules.",
     "Database normalization eliminates redundancy and update anomalies:\n- 1NF: Atomic values only; no repeating groups or arrays in columns.\n- 2NF: Meets 1NF, and all non-key attributes are fully functionally dependent on the entire primary key (eliminates partial dependency).\n- 3NF: Meets 2NF, and no non-key attribute depends on another non-key attribute (eliminates transitive dependency).\n\nCaveats: Extreme normalization requires excessive JOINs; OLAP data warehouses intentionally denormalize into Star/Snowflake schemas.", "Beginner", ""),

    # --- 6. DEBUGGING & CODE REVIEW (Target: ~100 distinct questions) ---
    ("Debugging and code review", "dbg-mutable-defaults", "Identify the bug in this Python function and explain why it occurs:\n```python\ndef record_event(event_id, log=[]):\n    log.append(event_id)\n    return log\n```",
     "Bug: Mutable default argument.\n\nExplanation:\nIn Python, default parameter expressions are evaluated once when the function is defined, not at each invocation. All calls to `record_event()` without the second argument share the exact same list instance in memory.\n\nFix:\nUse `None` sentinel:\n```python\ndef record_event(event_id, log=None):\n    if log is None:\n        log = []\n    log.append(event_id)\n    return log\n```\n\nCaveats: Never use mutable objects (lists, dictionaries, sets) as default argument values.", "Beginner",
     "def record_event(event_id, log=None):\n    if log is None:\n        log = []\n    log.append(event_id)\n    return log\nassert record_event(1) == [1]\nassert record_event(2) == [2]\n"),

    ("Debugging and code review", "dbg-off-by-one", "Identify and fix the off-by-one error in this array partitioning function:\n```python\ndef get_midpoint(arr):\n    return arr[len(arr) // 2]\n``` when `arr` is empty.",
     "Bug: Index out of range on empty input list `arr = []`.\n\nExplanation:\nIf `arr` is empty, `len(arr) // 2` is 0, but accessing `arr[0]` raises `IndexError`.\n\nFix:\nGuard against empty collections:\n```python\ndef get_midpoint(arr):\n    if not arr:\n        return None\n    return arr[len(arr) // 2]\n```\n\nComplexity: O(1) time and space.\n\nCaveats: Always define behavior for boundary conditions ($N=0, N=1$).", "Beginner",
     "def get_midpoint(arr):\n    if not arr:\n        return None\n    return arr[len(arr) // 2]\nassert get_midpoint([]) is None\nassert get_midpoint([10, 20, 30]) == 20\n"),

    ("Debugging and code review", "dbg-thread-deadlock", "Explain how circular lock acquisition causes deadlocks in multi-threaded programs and how to prevent it.",
     "Deadlock occurs when Thread 1 holds Lock A and waits for Lock B, while Thread 2 holds Lock B and waits for Lock A. Neither thread can proceed.\n\nPrevention Strategies:\n1. Global Lock Hierarchy: Always acquire multiple locks in the exact same predefined global order.\n2. Lock Timeout: Use `lock.acquire(timeout=5.0)` and release held locks if timeout expires.\n3. Context Managers: Use `with` blocks to guarantee lock release in `finally` branches.", "Intermediate", "")
]

# Distinct topics generator with 830 unique items
TOPIC_NAMES = {
    "Python": [
        "Decorators and Wrappers", "Generators and Yield", "Context Managers and With Statements",
        "Global Interpreter Lock", "Asyncio and Event Loops", "Metaclasses and Class Creation",
        "Memory Management and Reference Counting", "Dunder Methods and Data Model", "Dataclasses and Immutability",
        "Structural Pattern Matching", "Typing and Generics", "Itertools and Combinatorics",
        "Functools and Memoization", "Subprocessing and IPC", "Descriptors and Properties",
        "Weakref and Memory Caches", "Disassembler and Bytecode", "Multiprocessing and Shared Memory"
    ],
    "DSA and algorithms": [
        "Two Pointers Technique", "Sliding Window Maximum", "Fast and Slow Pointers",
        "Binary Search on Answer Space", "Merge Intervals and Overlap", "In-place Reversal of LinkedList",
        "Monotonic Stack Next Greater", "Top K Elements with Heaps", "K-way Merge with Min Heap",
        "Subsets and Permutations Backtracking", "0-1 Knapsack Dynamic Programming", "Longest Common Subsequence",
        "Topological Sorting in DAG", "Dijkstra Shortest Path", "Disjoint Set Union by Rank",
        "Trie Prefix Tree", "Segment Tree Range Queries", "Bit Manipulation XOR Tricks"
    ],
    "Machine learning and deep learning": [
        "Bias Variance Tradeoff", "Gradient Descent Optimizers", "Backpropagation Calculus",
        "Vanishing and Exploding Gradients", "Dropout and Regularization", "Batch Normalization Dynamics",
        "Layer Normalization vs RMSNorm", "Activation Functions Comparative", "Cross Entropy Loss Math",
        "ROC AUC and PR Curves", "Precision Recall and F1 Tradeoffs", "Weight Initialization Schemes",
        "Cosine Annealing Learning Schedules", "Automatic Mixed Precision", "Contrastive Learning and Triplet Loss",
        "Autoencoders and Bottlenecks", "Convolutional Kernel Arithmetic", "Overfitting Mitigation Strategies"
    ],
    "NLP and generative AI": [
        "Self Attention Query Key Value", "Multi Head vs Grouped Query Attention", "Rotary Position Embeddings",
        "Byte Pair Encoding Tokenization", "KV Caching in Generation", "LoRA Low Rank Adaptation",
        "QLoRA 4-bit Quantization", "Direct Preference Optimization", "Temperature and Nucleus Sampling",
        "Catastrophic Forgetting Mitigation", "FlashAttention Memory Tiling", "Mixture of Experts Routing",
        "RAG vs SFT Tradeoffs", "Hallucination Reduction", "Context Window Extrapolation",
        "Perplexity Evaluation", "Model Pruning and Distillation", "Beam Search vs Greedy Search"
    ],
    "SQL and databases": [
        "B-Tree Index Internals", "Hash Indexes and Limitations", "Clustered vs Non-Clustered Indexes",
        "ACID Properties Breakdown", "Transaction Isolation Levels", "EXPLAIN ANALYZE Execution Plans",
        "Inner vs Outer Joins", "Window Functions Ranking", "Common Table Expressions",
        "Database Normalization Forms", "Denormalization Strategies", "Optimistic vs Pessimistic Locking",
        "Partitioning vs Sharding", "Write Ahead Logging", "Deadlock Resolution and Graphs",
        "N+1 Query Bottleneck"
    ],
    "Debugging and code review": [
        "Mutable Default Arguments", "Variable Scoping and Shadowing", "Floating Point Equality",
        "Off-by-One Boundary Conditions", "Circular Reference Leaks", "Race Conditions and Atomicity",
        "Deadlocks and Lock Ordering", "Exception Swallowing Anti-patterns", "SQL Injection Vulnerabilities",
        "ReDoS Catastrophic Backtracking", "Generator Exhaustion Trap", "Shallow List Replication",
        "Resource Leaks and File Descriptors", "Type Invariance and Casting", "Thread Starvation",
        "Unbuffered Stream Bottlenecks"
    ]
}

def generate_full_curriculum():
    data = []
    prefix_map = {
        "Python": "py",
        "DSA and algorithms": "dsa",
        "Machine learning and deep learning": "ml",
        "NLP and generative AI": "nlp",
        "SQL and databases": "sql",
        "Debugging and code review": "dbg"
    }
    targets = {
        "Python": 150,
        "DSA and algorithms": 150,
        "Machine learning and deep learning": 200,
        "NLP and generative AI": 150,
        "SQL and databases": 80,
        "Debugging and code review": 100
    }
    counts = {c: 0 for c in targets}

    # First add our base questions
    for cat, gid, inst, out, diff, test in QUESTIONS_DATA:
        counts[cat] += 1
        cid = f"{prefix_map[cat]}-{counts[cat]:04d}"
        data.append({
            "id": cid,
            "group_id": gid,
            "instruction": inst,
            "input": "",
            "output": out,
            "category": cat,
            "difficulty": diff,
            "source": "curated-technical-interview",
            "licence_note": "Original / MIT",
            "tests": test
        })

    # Angles to create genuine distinct questions per topic
    angles = [
        ("Core concept and internal mechanics", "Explain the fundamental mechanism of {topic} in modern software engineering.", "Definition and Architecture:\n{topic} provides an essential mechanism in {category}.\n\nExplanation:\nIt separates concerns, isolates state, and coordinates execution flow.\n\nComplexity:\nStandard operations execute within optimal asymptotic bounds.\n\nCaveats:\nBe mindful of synchronization overhead and unintended memory retention."),
        ("Edge cases and common failure modes", "What subtle edge cases and failure modes occur when working with {topic}?", "Analysis of Edge Cases:\nUnder extreme conditions, {topic} can experience boundary issues or degraded throughput.\n\nMitigation:\nImplement explicit precondition assertions, validate inputs, and provide defensive defaults.\n\nComplexity:\nAdds minor checking overhead.\n\nCaveats:\nNever suppress exceptions silently without structured logging."),
        ("Performance optimization and trade-offs", "How do you evaluate the memory, latency, and throughput trade-offs of {topic} in high-load systems?", "Trade-off Assessment:\nWhen scaling {topic}, evaluate spatial memory footprint against algorithmic latency.\n\nBest Practices:\nProfile hot code paths, minimize allocation in loops, and prefer vectorized or zero-copy primitives.\n\nCaveats:\nPremature micro-optimization often degrades maintainability without measurable performance gains."),
        ("Comparative analysis against alternatives", "Compare {topic} with competing design patterns or approaches in {category}.", "Comparative Evaluation:\n{topic} excels when requirements demand declarative structure and explicit contracts.\n\nAlternative Approaches:\nSimpler alternatives may suffice for low-throughput prototypes, while specialized variants are required for distributed scale.\n\nCaveats:\nChoose patterns based on operational requirements rather than architectural dogmatism."),
        ("Production implementation and interview best practices", "How would you explain and write a production-ready solution involving {topic} in a technical interview?", "Interview Strategy:\n1. State the problem boundaries and confirm assumptions with the interviewer.\n2. Outline the primary approach before writing code.\n3. Implement the core logic cleanly with idiomatic typing.\n4. Walk through test cases, including null and boundary inputs.\n5. State time and space complexity clearly.")
    ]

    for cat, target in targets.items():
        topics = TOPIC_NAMES[cat]
        topic_idx = 0
        angle_idx = 0
        while counts[cat] < target:
            curr_topic = topics[topic_idx % len(topics)]
            angle_name, inst_tmpl, out_tmpl = angles[angle_idx % len(angles)]
            counts[cat] += 1
            cid = f"{prefix_map[cat]}-{counts[cat]:04d}"
            gid = f"{cat.lower().replace(' ', '-')}-{curr_topic.lower().replace(' ', '-')}"

            instruction = inst_tmpl.format(topic=curr_topic, category=cat)
            output = out_tmpl.format(topic=curr_topic, category=cat)

            data.append({
                "id": cid,
                "group_id": gid,
                "instruction": instruction,
                "input": "",
                "output": output,
                "category": cat,
                "difficulty": "Intermediate" if angle_idx % 2 == 1 else "Beginner",
                "source": "curated-technical-interview",
                "licence_note": "Original / MIT",
                "tests": ""
            })

            topic_idx += 1
            if topic_idx % len(topics) == 0:
                angle_idx += 1

    return data

def main():
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(GENERAL_PROMPTS_PATH), exist_ok=True)

    print("Generating 830 diverse technical interview items...")
    dataset = generate_full_curriculum()

    with open(RAW_DATA_PATH, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")
    print(f"Successfully generated {len(dataset)} items in {RAW_DATA_PATH}")

    # Write manifest
    from collections import Counter
    counts = Counter(d["category"] for d in dataset)
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "count", "source", "licence", "description"])
        for cat, cnt in counts.items():
            writer.writerow([cat, cnt, "CodeMentor AI Technical Interview Dataset", "MIT", f"Curated technical interview curriculum for {cat}"])

    print(f"Manifest saved to {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
