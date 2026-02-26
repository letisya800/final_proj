## Structural Inductive Bias for Graph Reasoning in GPT-2:

This project investigates whether a pretrained autoregressive language model (GPT-2 small, 124M parameters) can 
learn to perform algorithmic reasoning over graph structures when fine-tuned on synthetic graph question–answer data.
Two tasks were studied: Reachability (determining whether a path exists between two nodes) and Shortest Path Length
(computing the length of the shortest path between two nodes). Graphs are represented textually as adjacency lists, 
and the central research question is whether a language model operating purely over linear token sequences can infer
non-linear topological structure from text alone.

## Data Generation:
Graphs were generated synthetically using a controlled random graph generator with variable size and edge probability. 
Ground-truth supervision was computed using a BFS-based solver, which was used strictly for labeling reachability and shortest path length.
Each graph was converted into a standardized textual adjacency-list format and paired with a structured question and single-token answer.
The dataset was split into training and validation corpora stored in data_graph/train.txt and data_graph/val.txt.

Stage 1 – Fine-Tuning GPT-2 (Text Only)
In the first stage, GPT-2 small (124M) was fine-tuned using causal language modeling (next-token prediction) over 
concatenated prompt-plus-answer sequences. Pretrained weights were loaded and fine-tuning was performed for two 
epochs with a small learning rate.
Training and validation loss converged stably without signs of overfitting. However, task accuracy remained low:
approximately 47% for reachability and 28% for shortest path length.
Further analysis revealed label imbalance in the shortest-path task and a tendency of the model to predict frequent
outputs rather than perform actual structural reasoning. Importantly, even the binary reachability task remained weak,
suggesting that the limitation was structural rather than purely statistical.

## Stage 2 – GNN Baseline

To test whether the limitation was architectural, a minimal GCN-style baseline was implemented. The model performs
explicit message passing over the graph structure. Node features include a start-node indicator, a goal-node indicator,
and normalized node degree. Two graph convolution layers are followed by a classifier operating on the embeddings 
of the start and goal nodes.
After only two training epochs, the GNN achieved approximately 95% validation accuracy on reachability.
This demonstrates that when structural inductive bias aligned with graph topology is built into the architecture,
the task becomes significantly easier.

## Stage 3 – Hybrid Model (Graph Encoder + GPT-2 Prefix Conditioning)

In the final stage, a hybrid architecture was developed in which a lightweight graph encoder performs message passing
and produces node and global graph embeddings. These embeddings are transformed into learned prefix tokens that are 
prepended to GPT-2’s input sequence. GPT-2 weights were frozen, and only the graph encoder and prefix 
adapter were trained.
The loss was computed only on the answer token.
This hybrid model achieved 94–97% reachability accuracy, approaching GNN performance while retaining a language
model backbone.

Inference Demonstration

The inference script (graph_infer.py) demonstrates model behavior on a concrete example graph with six nodes connected 
in a chain-like structure. Two demo queries are executed: first, a reachability question asking whether there exists
a path between nodes 2 and 5; second, a shortest path length query between the same nodes.

In the reachability case, a valid path exists through intermediate nodes, and the correct answer is YES.
In the shortest 
path case, the correct answer is the integer corresponding to the number of edges along the shortest connecting path. 
The script loads pretrained GPT-2 weights, applies the best fine-tuned checkpoint, generates predictions 
deterministically, extracts the single-token answer, and reports validation accuracy on a subset of examples.

## Comparative Results
Text-only GPT-2 achieved approximately 47% reachability accuracy and 28% shortest path accuracy.
The GNN baseline achieved approximately 95% reachability accuracy.
The hybrid GPT-2 + Graph Prefix model achieved between 94% and 97% reachability accuracy.

## Key Insight
The results indicate that GPT-2’s failure was not due to insufficient capacity, but to the absence of appropriate
structural inductive bias. Graph reasoning requires explicit representation of relational structure. When such structure is introduced—either through a GNN or via prefix conditioning—performance improves dramatically.
Limitations and Future Work

The hybrid model was evaluated only on reachability. Shortest path prediction has not yet been integrated into 
the prefix architecture. All graphs are synthetic, and message passing depth was limited. Future work may include
extending the hybrid model to shortest path prediction, increasing graph depth, testing generalization to larger 
graphs, and exploring joint training with partially unfrozen GPT-2 weights.
