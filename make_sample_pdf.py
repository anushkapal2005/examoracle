"""Creates sample notes to test ExamOracle. Replace them with your own college notes later.

    python make_sample_pdf.py          -> docs/sample_deep_learning_notes.pdf (the default sample)
    python make_sample_pdf.py --dbms   -> docs/sample_dbms_notes.pdf (used by: python evaluate.py --dbms)

The Deep Learning units follow the topics that appear in Deep Learning question papers."""

import sys
from pathlib import Path
from fpdf import FPDF

DEEP_LEARNING = {
    "Unit 1: Introduction, Perceptron and MLP": """
Deep learning is a branch of machine learning that uses neural networks with many layers to learn
representations of data directly from raw input. In a rule-based system a programmer writes the rules; in
classical machine learning a person designs the features and the model learns the mapping; in deep learning
the network learns the features itself. This is called representation learning: early layers learn simple
patterns such as edges, and deeper layers combine them into complex concepts such as faces.
A perceptron is the simplest neural unit. It computes a weighted sum of its inputs plus a bias and passes it
through a step function: output = 1 if (w.x + b) > 0, else 0. It is modelled on a biological neuron, where
dendrites receive signals, the cell body sums them and the axon fires if a threshold is crossed. The
perceptron learning rule updates the weights using the error: w = w + lr * (target - output) * x.
Limitation (XOR problem): a single perceptron draws one straight line (a linear decision boundary), so it can
only solve linearly separable problems such as AND and OR. XOR is not linearly separable: the points (0,1)
and (1,0) belong to one class and (0,0) and (1,1) to the other, and no single line separates them.
A multilayer perceptron (MLP) solves this. An MLP has an input layer, one or more hidden layers and an
output layer, and every neuron is connected to all neurons in the next layer (fully connected). A network
with one hidden layer is a shallow network; with many hidden layers it is a deep network. With a hidden
layer and a non-linear activation, an MLP can represent XOR. A feed-forward network passes information in
one direction only, from input to output, with no loops. The number of weights between two fully connected
layers is (nodes in first layer) x (nodes in second layer); for example 20 inputs and 8 hidden nodes give
160 connections.""",

    "Unit 2: Training - Loss, Backpropagation and Optimizers": """
A loss function measures how wrong the predictions are. Mean Squared Error (MSE) averages the squared
differences between prediction and target and is used for regression. Cross-entropy loss compares predicted
class probabilities with the true class and is used for classification, usually after a softmax output.
Hinge loss is used for maximum-margin classifiers such as SVMs and penalises predictions that are on the
wrong side of the margin.
Gradient descent minimises the loss by moving each weight a small step opposite to its gradient:
w = w - learning_rate * dLoss/dw. Batch gradient descent uses the whole dataset per step, stochastic
gradient descent (SGD) uses one example, and mini-batch gradient descent uses a small batch, which is the
usual choice.
Backpropagation computes these gradients efficiently. In the forward pass the input flows through the
network to produce an output and a loss. In the backward pass the chain rule is applied layer by layer from
the output back to the input, so each layer reuses the gradient already computed for the layer after it.
Optimizers improve on plain SGD. Momentum adds a fraction of the previous update to smooth the path and speed
up training. Adagrad gives each parameter its own learning rate, shrinking it for parameters that receive
large gradients; its learning rate can become too small over time. RMSprop fixes this by using a moving
average of squared gradients. Adam combines momentum and RMSprop and is the most common default.
Hyperparameters are settings chosen before training: the learning rate (too high diverges, too low is slow),
the batch size (samples per update), and the number of epochs (full passes over the training data).
Weight initialization matters: all-zero weights make every neuron learn the same thing. Xavier (Glorot)
initialization suits sigmoid and tanh, and He initialization suits ReLU. Greedy layer-wise training trains
one layer at a time and then fine-tunes the whole network; it was used to train early deep networks.""",

    "Unit 3: Activation Functions": """
An activation function adds non-linearity to a neuron. Without it, stacking layers would still produce only a
linear function, so the network could not learn complex patterns.
Sigmoid: f(x) = 1 / (1 + e^-x). Range 0 to 1, useful for probabilities in binary classification.
Disadvantage: it saturates for large positive or negative inputs, so gradients become very small (the
vanishing gradient problem), and its output is not zero-centred.
Tanh: range -1 to +1 and zero-centred, which usually trains better than sigmoid, but it also saturates.
ReLU (Rectified Linear Unit): f(x) = max(0, x). Range 0 to infinity. It is cheap to compute and does not
saturate for positive inputs, so it reduces the vanishing gradient problem and is the default for hidden
layers. Disadvantage: neurons whose input stays negative output zero and stop learning (dying ReLU).
Leaky ReLU: f(x) = x for x > 0 and 0.01x otherwise, which keeps a small gradient for negative inputs.
Softmax: turns a vector of scores into probabilities that are all positive and sum to 1. It is used in the
output layer for multi-class classification together with cross-entropy loss.""",

    "Unit 4: Overfitting, Underfitting and Regularization": """
Underfitting happens when a model is too simple to capture the pattern: both training and test error are
high (high bias). Overfitting happens when a model memorises the training data, including noise: training
error is low but test error is high (high variance). The bias-variance trade-off is about finding a model
complex enough to learn the pattern but not so complex that it memorises noise.
Data is split into a training set (to learn weights), a validation set (to tune hyperparameters and decide
when to stop) and a test set (to measure final performance on unseen data). In k-fold cross validation the
data is split into k parts; the model is trained k times, each time validating on a different part, and the
scores are averaged. This gives a more reliable estimate when data is limited.
Regularization techniques reduce overfitting:
L1 regularization adds lambda * sum(|w|) to the loss. It pushes some weights to exactly zero, giving sparse
models and acting as feature selection.
L2 regularization (weight decay) adds lambda * sum(w^2) to the loss. It keeps all weights small but rarely
exactly zero.
Dropout randomly switches off a fraction of neurons (for example 50%) during each training step, so the
network cannot rely on any single neuron. All neurons are used at test time.
Early stopping monitors validation loss and stops training when it stops improving, keeping the best
weights. Dropout changes the network during training, while early stopping decides when to stop training.
Other methods: data augmentation (creating new training examples by flipping, rotating or cropping images),
batch normalization (normalising each layer's inputs to stabilise and speed up training), and collecting
more data.""",

    "Unit 5: Convolutional Neural Networks (CNN)": """
A CNN is designed for grid data such as images. A convolution layer slides small filters (kernels), for
example 3x3, over the image and computes a dot product at each position, producing a feature map. Each
filter detects one pattern, such as an edge, wherever it appears, and the same weights are shared across
the whole image, so a CNN needs far fewer parameters than a fully connected network.
Stride is how many pixels the filter moves at each step. Padding adds a border of zeros: "valid" padding
adds none, so the output shrinks; "same" padding adds enough so the output has the same width and height
as the input.
A pooling layer reduces the size of feature maps. Max pooling keeps the largest value in each window and
keeps the strongest features; average pooling keeps the mean. Pooling cuts computation, reduces overfitting
and makes the network tolerant to small shifts in the image.
A typical CNN for image classification: convolution + ReLU layers extract features, pooling layers shrink
them, a flatten step turns them into a vector, fully connected layers combine them, and a softmax layer
outputs class probabilities.
Famous architectures: LeNet-5 (1998) is a small early CNN for digit recognition, using 5x5 filters and
average pooling. AlexNet (2012) won ImageNet using ReLU, dropout and GPUs. VGG-16 uses 16 weight layers
built only from 3x3 convolutions and 2x2 max pooling, showing that depth with small filters works well.
GoogLeNet uses inception modules that apply several filter sizes in parallel. ResNet adds skip (residual)
connections that pass a layer's input directly to a later layer, so gradients flow back easily; this
solves the degradation and vanishing gradient problems and allows networks of over 100 layers.
A 3D CNN uses 3D filters that move across width, height and time, so it learns motion from video clips. It
is used for action recognition and event detection in videos and for 3D medical scans.""",

    "Unit 6: Recurrent Neural Networks (RNN), LSTM and GRU": """
A recurrent neural network processes sequences such as text, speech and time series. At each time step it
takes the current input and its hidden state from the previous step, so it has a memory of earlier inputs.
The same weights are reused at every step. RNNs are trained with backpropagation through time (BPTT), which
unrolls the network over the sequence and applies backpropagation.
Difficulties in training RNNs: gradients are multiplied many times across time steps, so they can shrink to
almost zero (vanishing gradients, making long-term dependencies hard to learn) or grow very large (exploding
gradients, making training unstable). Solutions include gradient clipping for exploding gradients and gated
architectures such as LSTM and GRU for vanishing gradients.
LSTM (Long Short-Term Memory) adds a cell state that carries information across many steps, controlled by
three gates. The forget gate decides what to remove from the cell state, the input gate decides what new
information to add, and the output gate decides what to output as the hidden state. Because the cell state
is updated mostly by addition, gradients survive over long sequences.
GRU (Gated Recurrent Unit) is a simpler version with two gates: an update gate (how much of the past to
keep) and a reset gate (how much of the past to forget when computing the new candidate). It has no separate
cell state, has fewer parameters and trains faster than LSTM, with similar accuracy on many tasks.
A bidirectional LSTM runs one LSTM forward and another backward over the sequence and combines them, so
each output uses both past and future context; it is useful when the whole sequence is available, such as
in translation.""",

    "Unit 7: Autoencoders": """
An autoencoder is a neural network trained to reproduce its input at its output. It is unsupervised because
the input itself is the target. It has three parts: the encoder compresses the input into a smaller
representation, the bottleneck (code or latent layer) holds this compressed representation, and the decoder
reconstructs the input from it. The loss is the reconstruction error, for example MSE. Because the
bottleneck is small, the network must learn the most important features of the data.
Important hyperparameters are the size of the bottleneck (code size), the number of layers, the number of
nodes per layer and the reconstruction loss function.
An undercomplete autoencoder has a bottleneck smaller than the input, which forces compression. A
regularized autoencoder may have a larger code but adds a penalty to stop it from simply copying: a sparse
autoencoder penalises active neurons, and a contractive autoencoder penalises sensitivity to small input
changes.
A denoising autoencoder is given a corrupted input, for example with random noise added, and is trained to
output the original clean input. This forces it to learn robust features instead of copying, and it can be
used to remove noise from images. A stochastic autoencoder uses random (probabilistic) encoding and decoding
rather than fixed mappings.
A variational autoencoder (VAE) encodes each input as a probability distribution (a mean and a variance)
instead of a single point, and samples from it before decoding. A standard autoencoder only compresses and
reconstructs; a VAE also learns a smooth latent space, so new data can be generated by sampling from it.
Applications of autoencoders: dimensionality reduction, image denoising, anomaly detection (inputs with high
reconstruction error are unusual), feature learning and data generation with VAEs.""",

    "Unit 8: Transfer Learning, Siamese Networks and GANs": """
Transfer learning reuses a model trained on a large dataset, such as ImageNet, for a new task with less
data. In feature extraction, the pre-trained layers are frozen and only a new output layer is trained. In
fine-tuning, some of the later pre-trained layers are also trained with a small learning rate. Transfer
learning saves training time and works well when the new data is small. Common pre-trained models are VGG,
ResNet and BERT.
A Siamese network has two identical sub-networks that share the same weights. Each takes one input and
produces an embedding, and the distance between the two embeddings shows how similar the inputs are. It is
used for face verification, signature verification and one-shot learning. Pros: it needs only a few
examples per class and can compare classes never seen in training. Cons: training needs carefully chosen
pairs and takes longer, and it outputs a similarity score rather than class probabilities. Training uses
contrastive loss, or triplet loss, which takes an anchor, a positive (same class) and a negative (different
class) and pulls the anchor closer to the positive than to the negative by a margin.
A Generative Adversarial Network (GAN) has two networks trained against each other. The generator creates
fake data from random noise, and the discriminator tries to tell real data from fake. The discriminator is
trained to classify correctly, and the generator is trained to fool it; over time the generator produces
realistic data. GANs are used for image generation, super-resolution and data augmentation.
A Graph Convolutional Network (GCN) works on graph data, such as social networks or molecules, where each
node has neighbours instead of a fixed grid. Each layer updates a node's features by combining its
neighbours' features, unlike a CNN, which uses fixed-size filters on a regular grid of pixels.""",
}

DBMS = {
    "Unit 1: Introduction to DBMS": """
A Database Management System (DBMS) is software that stores, organises and retrieves data efficiently.
Examples are MySQL, PostgreSQL, Oracle and MongoDB. Compared with a file system, a DBMS reduces data
redundancy and inconsistency, supports concurrent access by many users, provides security through user
permissions, and offers backup and recovery. The three-level architecture (ANSI-SPARC) has an external
level (user views), a conceptual level (logical structure of the whole database) and an internal level
(physical storage). Data independence means changing one level does not force changes in the level above:
logical data independence and physical data independence.""",

    "Unit 2: ER Model and Keys": """
The Entity-Relationship (ER) model describes data as entities, attributes and relationships. An entity is a
real-world object such as Student or Course. Attributes describe an entity, for example roll_no and name.
Relationships connect entities, such as a Student ENROLLS in a Course. Cardinality can be one-to-one,
one-to-many or many-to-many. A super key is any set of attributes that uniquely identifies a row. A candidate
key is a minimal super key. The primary key is the candidate key chosen by the designer, and it cannot be NULL.
A foreign key is an attribute in one table that refers to the primary key of another table and enforces
referential integrity.""",

    "Unit 3: Normalization": """
Normalization is the process of organising tables to reduce redundancy and avoid insertion, update and
deletion anomalies. It works by decomposing a table using functional dependencies.
First Normal Form (1NF): every column holds atomic (single) values and there are no repeating groups.
Second Normal Form (2NF): the table is in 1NF and every non-key attribute depends on the whole primary key,
so there are no partial dependencies. This matters when the primary key is composite.
Third Normal Form (3NF): the table is in 2NF and there are no transitive dependencies, meaning a non-key
attribute must not depend on another non-key attribute.
Boyce-Codd Normal Form (BCNF): for every functional dependency X -> Y, X must be a super key.
Example: a table Student(roll_no, name, dept_id, dept_name) has the transitive dependency
roll_no -> dept_id -> dept_name. Splitting it into Student(roll_no, name, dept_id) and
Department(dept_id, dept_name) brings it to 3NF.""",

    "Unit 4: SQL and Transactions": """
SQL commands are grouped into DDL (CREATE, ALTER, DROP), DML (SELECT, INSERT, UPDATE, DELETE),
DCL (GRANT, REVOKE) and TCL (COMMIT, ROLLBACK, SAVEPOINT). A JOIN combines rows from two tables:
INNER JOIN returns matching rows, LEFT JOIN returns all rows from the left table, and FULL OUTER JOIN
returns all rows from both. GROUP BY with aggregate functions such as COUNT, SUM and AVG summarises data,
and HAVING filters groups.
A transaction is a unit of work that must follow the ACID properties: Atomicity (all or nothing),
Consistency (the database moves from one valid state to another), Isolation (concurrent transactions do not
interfere) and Durability (committed changes survive crashes). Concurrency problems include dirty reads,
lost updates and non-repeatable reads, which are prevented using locking protocols such as two-phase
locking (2PL).""",
}


# A heading for each topic inside a unit, like real class notes, so ExamOracle can tell where one
# topic ends and the next begins. Each heading is placed before the sentence its phrase starts;
# the text of the notes is not changed.
SECTIONS = {
    "Unit 1: Introduction, Perceptron and MLP": [
        ("What is Deep Learning", "Deep learning is a branch"),
        ("Deep Learning vs Rule-Based Systems", "In a rule-based system"),
        ("Perceptron", "A perceptron is the simplest"),
        ("Limitation of the Perceptron: the XOR Problem", "Limitation (XOR problem):"),
        ("Multilayer Perceptron (MLP)", "A multilayer perceptron (MLP) solves this."),
    ],
    "Unit 2: Training - Loss, Backpropagation and Optimizers": [
        ("Loss Functions", "A loss function measures"),
        ("Gradient Descent", "Gradient descent minimises"),
        ("Backpropagation", "Backpropagation computes these"),
        ("Optimizers: Momentum, Adagrad, RMSprop and Adam", "Optimizers improve on plain SGD."),
        ("Hyperparameters", "Hyperparameters are settings"),
        ("Weight Initialization", "Weight initialization matters:"),
    ],
    "Unit 3: Activation Functions": [
        ("Why Activation Functions are Needed", "An activation function adds"),
        ("Sigmoid", "Sigmoid: f(x)"),
        ("Tanh", "Tanh: range"),
        ("ReLU and Leaky ReLU", "ReLU (Rectified Linear Unit):"),
        ("Softmax", "Softmax: turns"),
    ],
    "Unit 4: Overfitting, Underfitting and Regularization": [
        ("Overfitting and Underfitting", "Underfitting happens when"),
        ("Training, Validation and Test Sets", "Data is split into"),
        ("L1 and L2 Regularization", "Regularization techniques reduce overfitting:"),
        ("Dropout and Early Stopping", "Dropout randomly switches"),
        ("Other Ways to Reduce Overfitting", "Other methods: data augmentation"),
    ],
    "Unit 5: Convolutional Neural Networks (CNN)": [
        ("Convolution", "A CNN is designed"),
        ("Stride and Padding", "Stride is how many"),
        ("Pooling", "A pooling layer reduces"),
        ("CNN for Image Classification", "A typical CNN for image classification:"),
        ("CNN Architectures: LeNet-5, AlexNet, VGG-16, GoogLeNet, ResNet", "Famous architectures:"),
        ("3D CNN", "A 3D CNN uses"),
    ],
    "Unit 6: Recurrent Neural Networks (RNN), LSTM and GRU": [
        ("Recurrent Neural Networks", "A recurrent neural network processes"),
        ("Difficulties in Training RNNs", "Difficulties in training RNNs:"),
        ("LSTM", "LSTM (Long Short-Term Memory)"),
        ("GRU", "GRU (Gated Recurrent Unit)"),
        ("Bidirectional LSTM", "A bidirectional LSTM"),
    ],
    "Unit 7: Autoencoders": [
        ("Autoencoder Architecture", "An autoencoder is a neural network"),
        ("Hyperparameters of an Autoencoder", "Important hyperparameters are"),
        ("Undercomplete and Regularized Autoencoders", "An undercomplete autoencoder"),
        ("Denoising and Stochastic Autoencoders", "A denoising autoencoder is given"),
        ("Variational Autoencoder (VAE)", "A variational autoencoder (VAE)"),
        ("Applications of Autoencoders", "Applications of autoencoders:"),
    ],
    "Unit 8: Transfer Learning, Siamese Networks and GANs": [
        ("Transfer Learning", "Transfer learning reuses"),
        ("Siamese Networks and Triplet Loss", "A Siamese network has"),
        ("Generative Adversarial Networks (GAN)", "A Generative Adversarial Network (GAN)"),
        ("Graph Convolutional Networks (GCN)", "A Graph Convolutional Network (GCN)"),
    ],
}


def sections(title, body):
    """Split a unit's text into (heading, text) parts at the phrases in SECTIONS."""
    text = " ".join(body.split())
    marks = SECTIONS.get(title)
    if not marks:
        return [("", text)]
    starts = [text.index(phrase) for _, phrase in marks]
    assert starts[0] == 0 and starts == sorted(starts), title
    ends = starts[1:] + [len(text)]
    return [(head, text[s:e].strip()) for (head, _), s, e in zip(marks, starts, ends)]


def write(pages, name):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for title, body in pages.items():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        for head, text in sections(title, body):
            if head:
                pdf.set_font("Helvetica", "B", 12)
                pdf.multi_cell(0, 7, head, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    out = Path(__file__).parent / "docs" / name
    out.parent.mkdir(exist_ok=True)
    pdf.output(str(out))
    print("Created", out)


if "--dbms" in sys.argv:
    write(DBMS, "sample_dbms_notes.pdf")
else:
    write(DEEP_LEARNING, "sample_deep_learning_notes.pdf")
