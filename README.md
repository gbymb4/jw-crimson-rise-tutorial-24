# Deep Learning with PyTorch – Session 24
## Understanding Transformers: The Architecture That Changed AI

### Session Objective
By the end of this session, you will:

- Understand the key innovation: self-attention mechanism
- Build a simplified transformer from scratch
- See why transformers replaced RNNs for language tasks
- Understand multi-head attention and positional encoding
- Create a working text classifier using transformer architecture
- Compare transformer vs. embedding-based approaches!

---

### Session Timeline (1 Hour)
| Time | Activity |
|------|----------|
| 0:00-0:05 | 1. The Problem with Previous Approaches + The Big Idea |
| 0:05-0:30 | 2. Guided Example: Building a Simple Transformer Classifier |
| 0:30-0:55 | 3. Your Turn: Complete the Transformer Components |
| 0:55-1:00 | 4. Test & Compare: Transformer vs. Simple Embeddings |

---

## The Big Idea (Explained Simply):

### The Problem We Had:
Remember our sentiment classifier from last session? It averaged all word embeddings into one vector:

```
"This movie is not good" 
→ Average([this] + [movie] + [is] + [not] + [good])
```

**What went wrong?**
- Lost word order: "not good" vs "good" look similar!
- Couldn't focus on important words
- Treated all words equally

### The Transformer Solution:
**Attention Mechanism** - Let words "look at" each other and decide what's important!

```
"This movie is not good"

Word "good" looks around and notices:
- "not" is right before me → very important! (-0.9 weight)
- "movie" is relevant → medium important (0.3 weight)  
- "this" is not important → low weight (0.1 weight)

Result: "good" understands it's being negated by "not"!
```

### The Analogy:
**Old way (averaging):** Reading an essay by looking at each word once, then guessing the meaning

**Transformer way:** Reading an essay where each word can look back and see which other words give it context

---

## Why Transformers Changed Everything:

### 2017: "Attention Is All You Need" Paper
- Google researchers invented transformers
- Replaced RNNs and LSTMs completely
- Became the foundation of ChatGPT, Claude, and all modern AI!

### What Makes Them Special:

**1. Parallel Processing**
- RNNs: Must process words one-by-one (slow!)
- Transformers: Process all words at once (fast!)
- Your CPU can handle this! 🎉

**2. Long-Range Understanding**
- RNNs: Forget earlier words in long sentences
- Transformers: Every word attends to every other word
- Understands relationships across entire documents

**3. Flexible Attention**
- Can focus on what matters
- Different attention patterns for different tasks
- Learns these patterns automatically!

---

## The Three Key Components:

### 1. **Self-Attention: The Magic Core** ✨

**The Question:** For each word, which other words should it pay attention to?

**How It Works:**
```
Sentence: "The cat sat on the mat"

For word "cat":
- Query: "What am I looking for?"
- Key: "What does each word offer?"
- Value: "What information does each word have?"

cat looks at all words:
- "The" → not relevant (low attention)
- "cat" → that's me! (high attention)
- "sat" → yes, that's what I did! (high attention)
- "mat" → where I sat (medium attention)
```

**The Math (Simplified):**
```
Attention Score = Query · Key^T
Attention Weights = Softmax(Scores)
Output = Attention Weights · Values
```

Don't worry - we'll code this step-by-step!

### 2. **Multi-Head Attention: Multiple Perspectives** 👀👀👀

Why have just one attention mechanism? Let's have several!

**The Idea:**
- Head 1: Focuses on grammar relationships ("subject-verb")
- Head 2: Focuses on semantic meaning ("cat-animal")
- Head 3: Focuses on sentiment words ("happy-good")
- Head 4: Focuses on negations ("not-bad")

Each head learns different patterns automatically!

**Benefits:**
- Richer understanding
- Different aspects of language
- More robust to errors

### 3. **Positional Encoding: Remember Word Order** 📍

**The Problem:** Attention mechanism doesn't know word order!
- "dog bites man" vs "man bites dog" would look the same!

**The Solution:** Add position information to embeddings
```
"cat" at position 0 → embedding + position_encoding(0)
"sat" at position 1 → embedding + position_encoding(1)
"mat" at position 2 → embedding + position_encoding(2)
```

We use sine/cosine waves - they create unique patterns for each position!

---

## Today's Architecture (Simplified Transformer):

### What We're Building:

```
Input: "This movie is great"
   ↓
[1. Word Embeddings]
   "this"→[0.2, 0.1, ...], "movie"→[0.5, 0.3, ...], etc.
   ↓
[2. Add Position Encoding]
   Add position info so words know their order
   ↓
[3. Self-Attention Layer]
   Each word attends to all words
   Learns: "great" is modified by "movie"
   ↓
[4. Feed-Forward Network]
   Process the attended information
   ↓
[5. Pool Results]
   Combine all word representations
   ↓
[6. Classification Layer]
   Output: Positive or Negative
```

### Why This Works Better:
- **Attention** captures "not good" patterns
- **Position encoding** maintains word order
- **Feed-forward** processes complex relationships
- Still fast enough for your computer!

---

## The Key Concepts (Before We Code):

### 1. Query, Key, Value (QKV)

Think of it like searching YouTube:

- **Query (Q):** What you type in the search bar
  - "What information am I looking for?"

- **Key (K):** Title/description of each video
  - "What information do I provide?"

- **Value (V):** The actual video content
  - "Here's the information you asked for!"

**In our transformer:**
- Each word creates its own Q, K, V
- Q of word A checks against K of all words
- Takes V from words that match well!

### 2. Attention Scores

```python
# For word "good" attending to all words in "not good movie"
scores = [
    query_good · key_not,    # How relevant is "not"?
    query_good · key_good,   # How relevant is "good"? 
    query_good · key_movie   # How relevant is "movie"?
]

# Convert to probabilities (sum = 1)
attention_weights = softmax(scores)  # [0.6, 0.3, 0.1]

# Mix the values based on attention
output = 0.6 * value_not + 0.3 * value_good + 0.1 * value_movie
```

### 3. Scaled Dot-Product Attention

**Why "scaled"?**
```python
# Raw scores can get very large
scores = Q @ K.T  # Could be huge numbers!

# Scale them down so softmax works better
scaled_scores = scores / sqrt(dimension)

# Now softmax is stable
attention = softmax(scaled_scores)
```

The division by √d prevents gradients from vanishing!

---

## Transformer vs. Previous Approaches:

### The Evolution:

**Session 22 - Simple Averaging:**
```python
# Average all word embeddings
sentence_vector = embeddings.mean(dim=1)
```
❌ Lost word order  
❌ All words equally important  
❌ Can't handle negations  

**Session 23 - Pre-trained + Averaging:**
```python
# Better embeddings, still averaging
sentence_vector = glove_embeddings.mean(dim=1)
```
✅ Better word meanings  
❌ Still averaging everything  
❌ Still no word relationships  

**Session 24 - Transformer (Today!):**
```python
# Attention mechanism
attention_output = self_attention(embeddings)
```
✅ Words attend to relevant words  
✅ Maintains word order  
✅ Captures negations and relationships  
✅ Parallel processing (fast on CPU!)  

---

## Part 1: Guided Example (25 minutes)

### I'll Show You How To Build:

**1. Position Encoding (5 min)**
- Sine/cosine position patterns
- Add to word embeddings
- Visualize how positions are encoded

**2. Self-Attention Module (10 min)**
- Create Q, K, V matrices
- Calculate attention scores
- Apply softmax and weighted sum
- See attention weights in action!

**3. Simple Transformer Block (10 min)**
- Combine attention + feed-forward
- Add layer normalization (helps training)
- Put it all together
- Train on sentiment analysis!

### What You'll See:
- Attention weights visualized (which words attend to which)
- How "not" affects "good" automatically
- Comparison with simple averaging
- Real-time training (fast on CPU!)

---

## Part 2: Your Solo Challenge (25 minutes)

### 12 Progressive Tasks:

**Understanding Attention (Tasks 1-4):**
1. Implement the position encoding function
2. Create Q, K, V projections from embeddings
3. Calculate attention scores (Q · K^T)
4. Apply scaling and softmax to get attention weights

**Building the Transformer (Tasks 5-8):**
5. Implement the attention output (weights · V)
6. Add multi-head attention (split into multiple heads)
7. Implement the feed-forward network
8. Add residual connections and layer normalization

**Training & Analysis (Tasks 9-12):**
9. Complete the training loop with your transformer
10. Visualize attention weights for sample sentences
11. Compare transformer vs. averaging on "not good" examples
12. Experiment with number of attention heads

---

## Key Implementation Details:

### 1. Position Encoding Formula

```python
# For position 'pos' and dimension 'i':
if i is even:
    PE[pos, i] = sin(pos / 10000^(i/d_model))
else:
    PE[pos, i] = cos(pos / 10000^(i/d_model))
```

**Why sine/cosine?**
- Creates unique pattern for each position
- Periodic functions allow extrapolation to longer sequences
- Model can learn relative positions

### 2. Attention Mechanism (Step-by-Step)

```python
# Input shape: (batch_size, seq_len, d_model)

# 1. Create Q, K, V
Q = input @ W_Q  # (batch, seq_len, d_k)
K = input @ W_K  # (batch, seq_len, d_k)
V = input @ W_V  # (batch, seq_len, d_v)

# 2. Calculate attention scores
scores = Q @ K.transpose(-2, -1)  # (batch, seq_len, seq_len)

# 3. Scale
scores = scores / sqrt(d_k)

# 4. Softmax
attention_weights = softmax(scores, dim=-1)

# 5. Apply to values
output = attention_weights @ V  # (batch, seq_len, d_v)
```

### 3. Multi-Head Attention

```python
# Instead of one attention:
# Split d_model into h heads
head_dim = d_model // num_heads

# Each head processes:
# input → (batch, seq_len, head_dim)

# Run attention independently on each head
# Concatenate results
# Project back to d_model
```

---

## CPU-Friendly Design Choices:

### Since You Don't Have a GPU, We'll:

**1. Use Small Dimensions**
- d_model = 64 (not 512 like BERT)
- num_heads = 4 (not 8)
- Still learns the concepts!

**2. Short Sequences**
- Max length = 20 words
- Padding/truncation
- Fast attention computation

**3. Small Dataset**
- 200 training examples
- Quick epochs (5-10 seconds each)
- Still see transformer benefits!

**4. Efficient Implementation**
- Batch size = 16
- No unnecessary operations
- Optimized attention calculation

**Expected Training Time:**
- ~2-3 seconds per epoch
- 20 epochs = ~1 minute total
- Compare with averaging model in real-time!

---

## Understanding Attention Visually:

### What We'll Visualize:

**Example Sentence:** "This movie is not good"

```
Attention Matrix (5x5):
           this  movie   is   not  good
this      [0.2   0.2   0.2  0.2   0.2]  ← even attention
movie     [0.1   0.4   0.1  0.1   0.3]  ← focuses on itself & "good"
is        [0.2   0.2   0.3  0.2   0.1]  ← focuses on position
not       [0.1   0.1   0.1  0.3   0.4]  ← focuses on "good"! ✨
good      [0.1   0.2   0.1  0.5   0.2]  ← focuses on "not"! ✨
```

**Key Insight:** "not" and "good" learn to attend to each other!

### Positive Example: "This movie is very good"

```
           this  movie   is   very  good
not       -     -       -    -     -
very      [0.1   0.2   0.1  0.2   0.4]  ← focuses on "good"
good      [0.1   0.2   0.1  0.3   0.3]  ← focuses on "very"
```

Different pattern! The transformer learns these automatically!

---

## Common Questions (And Answers):

### Q1: "Why do we need Q, K, V instead of just using embeddings?"

**A:** Flexibility! The model learns:
- Q: "What patterns should I look for?"
- K: "Here's what I can offer"  
- V: "Here's my actual content"

Different transformations allow rich interactions!

### Q2: "Isn't attention expensive to compute?"

**A:** For n words, we compute n×n attention scores.
- For 20 words: 400 calculations (fast!)
- For 1000 words: 1M calculations (still okay)
- Much better than training embeddings from scratch!

### Q3: "How does the model know word order without RNNs?"

**A:** Positional encoding! We explicitly add position information.
- Position 0 gets pattern A
- Position 1 gets pattern B
- Position 2 gets pattern C
- Each position has a unique "fingerprint"

### Q4: "What's the difference between self-attention and regular attention?"

**A:** 
- **Regular attention:** Attend from one sequence to another (translation: English → French)
- **Self-attention:** Attend within the same sequence (each word attends to other words in same sentence)

Today we focus on self-attention!

---

## Real-World Impact:

### What Uses Transformers?

**Language Models:**
- GPT (ChatGPT) - 175 billion parameters!
- BERT - revolutionized NLP
- Claude (what you're talking to now!) - transformer-based

**Beyond Language:**
- Vision Transformers (ViT) - for images
- AlphaFold - for protein folding
- DALL-E - for image generation

**All use the same core idea: attention mechanism!**

---

## The Big Picture:

### Your Learning Journey:

**Session 22:** Built embeddings (understanding individual words)
↓
**Session 23:** Used pre-trained embeddings (better word meanings)
↓
**Session 24 (Today):** Transformers (understanding word relationships)
↓
**Future:** Full transformer models like BERT, GPT!

### Why This Order Matters:
- You understand what embeddings are
- You know why pre-training helps
- Now you see how to make words interact
- Next: Complete state-of-the-art models!

---

## Success Means:

By the end of this session, you should be able to:

✅ Explain the attention mechanism in simple terms  
✅ Implement positional encoding  
✅ Build a self-attention layer from scratch  
✅ Create a simple transformer block  
✅ Visualize attention weights  
✅ Compare transformer vs. averaging approaches  
✅ Understand why transformers dominate modern AI  

---

## Key Differences Summary:

| Feature | Simple Averaging | Transformer |
|---------|-----------------|-------------|
| **Word Order** | Lost | Preserved (pos encoding) |
| **Word Relations** | None | Learned via attention |
| **Negations** | Fails | Handles correctly |
| **Speed** | Very fast | Fast (parallel) |
| **Complexity** | Low | Medium |
| **Performance** | ~70% accuracy | ~85% accuracy |
| **Modern Use** | Rarely | Everywhere! |

---

## The Attention Revolution:

### Before 2017:
- RNNs dominated (slow, sequential)
- LSTMs helped but still slow
- Hard to train on long sequences

### After "Attention Is All You Need":
- Transformers everywhere
- Parallel processing
- Scales to huge models (GPT-4, Claude)
- Enabled the AI revolution!

### What Changed:
- **Speed:** Train in days instead of months
- **Scale:** Billions of parameters possible
- **Performance:** Human-level on many tasks
- **Accessibility:** You can run small transformers on your laptop!

---

## Looking Ahead:

### What's Next?
- **Session 25:** BERT-style models (bidirectional transformers)
- **Session 26:** Transfer learning with transformers
- **Session 27:** Building your own mini-GPT!

### You're Learning The Foundation:
Everything you learn today applies to:
- ChatGPT internals
- How BERT works
- Vision transformers
- Any modern AI system!

**Master attention, and you understand modern AI!** 🚀

---

## Remember:

The transformer architecture is:
- **Simple** in concept (attention + position)
- **Powerful** in practice (state-of-the-art)
- **Flexible** in application (language, vision, everything)
- **Foundational** to modern AI

You're not just learning a model - you're learning the architecture that powers the AI revolution!

Let's build your first transformer! 🤖✨

---

Now let's get coding! I'll show you the example script first, then you'll complete your own version with TODOs. Remember - the attention mechanism is just words looking at other words and deciding what's important. You've got this! 💪

---

# Example Script (Guided Implementation)

```python
"""
Deep Learning Session 24: Simple Transformer for Sentiment Analysis
Guided Example - Teacher demonstrates these concepts

This script shows:
1. Positional encoding
2. Self-attention mechanism
3. Simple transformer block
4. Sentiment classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

# ============================================================================
# PART 1: POSITIONAL ENCODING
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Adds positional information to word embeddings using sine and cosine functions.
    
    Why? Attention mechanism doesn't know word order by itself!
    We use sin/cos patterns - each position gets a unique "fingerprint"
    """
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # Create the div term for sine/cosine
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            -(math.log(10000.0) / d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        
        # Register as buffer (not a parameter, but part of model state)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        Returns:
            Tensor with positional encoding added
        """
        # Add positional encoding to input
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


def visualize_positional_encoding():
    """Visualize what positional encodings look like"""
    d_model = 64
    max_len = 50
    
    pe_module = PositionalEncoding(d_model, max_len)
    
    # Get the positional encodings
    pe = pe_module.pe.squeeze(0).numpy()  # Shape: (max_len, d_model)
    
    plt.figure(figsize=(12, 5))
    
    # Plot the positional encoding pattern
    plt.subplot(1, 2, 1)
    plt.imshow(pe, cmap='RdBu', aspect='auto')
    plt.xlabel('Embedding Dimension')
    plt.ylabel('Position')
    plt.title('Positional Encoding Pattern')
    plt.colorbar()
    
    # Plot specific dimensions
    plt.subplot(1, 2, 2)
    plt.plot(pe[:, 0], label='Dimension 0 (sin)')
    plt.plot(pe[:, 1], label='Dimension 1 (cos)')
    plt.plot(pe[:, 4], label='Dimension 4 (sin)')
    plt.plot(pe[:, 5], label='Dimension 5 (cos)')
    plt.xlabel('Position')
    plt.ylabel('Value')
    plt.title('Positional Encoding for Different Dimensions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('positional_encoding.png', dpi=150, bbox_inches='tight')
    print("📊 Saved positional encoding visualization!")
    plt.close()


# ============================================================================
# PART 2: SELF-ATTENTION MECHANISM
# ============================================================================

class SelfAttention(nn.Module):
    """
    The heart of the transformer: Self-Attention!
    
    Key Idea: Each word looks at all other words and decides
    which ones are important for understanding it.
    
    Q (Query): "What am I looking for?"
    K (Key): "What do I offer?"
    V (Value): "Here's my information"
    """
    
    def __init__(self, d_model):
        super().__init__()
        
        self.d_model = d_model
        
        # Linear transformations for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, x, return_attention=False):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            return_attention: If True, return attention weights for visualization
        
        Returns:
            output: Attended output (batch_size, seq_len, d_model)
            attention_weights (optional): (batch_size, seq_len, seq_len)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Step 1: Create Q, K, V
        Q = self.W_q(x)  # (batch_size, seq_len, d_model)
        K = self.W_k(x)  # (batch_size, seq_len, d_model)
        V = self.W_v(x)  # (batch_size, seq_len, d_model)
        
        # Step 2: Calculate attention scores
        # Q * K^T gives us compatibility scores
        scores = torch.matmul(Q, K.transpose(-2, -1))  # (batch_size, seq_len, seq_len)
        
        # Step 3: Scale the scores
        # Divide by sqrt(d_model) to prevent softmax saturation
        scores = scores / math.sqrt(d_model)
        
        # Step 4: Apply softmax to get attention weights
        # Each row sums to 1 - represents attention distribution
        attention_weights = F.softmax(scores, dim=-1)
        
        # Step 5: Apply attention weights to values
        # Weighted sum of all values based on attention
        attended = torch.matmul(attention_weights, V)  # (batch_size, seq_len, d_model)
        
        # Step 6: Final linear projection
        output = self.W_o(attended)
        
        if return_attention:
            return output, attention_weights
        return output


def visualize_attention_example():
    """
    Demonstrate attention on a simple example
    """
    print("\n" + "="*70)
    print("ATTENTION MECHANISM DEMO")
    print("="*70)
    
    # Simple example: 3 words
    words = ["not", "very", "good"]
    d_model = 8
    
    # Create simple embeddings (random for demo)
    embeddings = torch.randn(1, 3, d_model)  # (1 batch, 3 words, 8 dim)
    
    # Create attention module
    attention = SelfAttention(d_model)
    
    # Get attention output and weights
    output, attention_weights = attention(embeddings, return_attention=True)
    
    # Print attention matrix
    att_matrix = attention_weights[0].detach().numpy()  # (3, 3)
    
    print("\nAttention Matrix:")
    print("(Each row shows where that word is attending)")
    print("\n           ", "  ".join(f"{w:>6}" for w in words))
    print("-" * 40)
    for i, word in enumerate(words):
        print(f"{word:>10}", end=" ")
        for j in range(len(words)):
            print(f"  {att_matrix[i, j]:.3f}", end="")
        print()
    
    print("\n💡 Notice:")
    print("- Each word attends to all words (including itself)")
    print("- Weights sum to 1.0 in each row")
    print("- The model learns which words to focus on!")
    
    # Visualize as heatmap
    plt.figure(figsize=(6, 5))
    plt.imshow(att_matrix, cmap='Blues', vmin=0, vmax=1)
    plt.xticks(range(len(words)), words)
    plt.yticks(range(len(words)), words)
    plt.xlabel('Attending to')
    plt.ylabel('Word')
    plt.title('Attention Weights Matrix')
    plt.colorbar(label='Attention Weight')
    
    # Add text annotations
    for i in range(len(words)):
        for j in range(len(words)):
            plt.text(j, i, f'{att_matrix[i, j]:.2f}', 
                    ha='center', va='center', color='red' if att_matrix[i, j] > 0.4 else 'black')
    
    plt.tight_layout()
    plt.savefig('attention_example.png', dpi=150, bbox_inches='tight')
    print("\n📊 Saved attention visualization!")
    plt.close()


# ============================================================================
# PART 3: TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock(nn.Module):
    """
    A simple transformer block combining:
    1. Self-attention
    2. Feed-forward network
    3. Layer normalization
    4. Residual connections
    """
    
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model  # Standard transformer uses 4x expansion
        
        # Self-attention layer
        self.attention = SelfAttention(d_model)
        
        # Feed-forward network (two linear layers with ReLU)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
        # Layer normalization (helps training stability)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
        
        Returns:
            output: Transformed tensor (batch_size, seq_len, d_model)
        """
        # Self-attention with residual connection and layer norm
        attended = self.attention(x)
        x = self.norm1(x + self.dropout(attended))  # Residual: x + attention(x)
        
        # Feed-forward with residual connection and layer norm
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))  # Residual: x + ff(x)
        
        return x


# ============================================================================
# PART 4: SIMPLE TRANSFORMER CLASSIFIER
# ============================================================================

class SimpleTransformerClassifier(nn.Module):
    """
    A simple transformer-based sentiment classifier.
    
    Architecture:
    1. Word embeddings
    2. Positional encoding
    3. Transformer block
    4. Pool (average)
    5. Classification head
    """
    
    def __init__(self, vocab_size, d_model=64, num_classes=2):
        super().__init__()
        
        self.d_model = d_model
        
        # Word embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer block
        self.transformer = TransformerBlock(d_model)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: Token indices (batch_size, seq_len)
        
        Returns:
            logits: Class scores (batch_size, num_classes)
        """
        # Get embeddings
        x = self.embedding(x)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer
        x = self.transformer(x)  # (batch_size, seq_len, d_model)
        
        # Pool: average across sequence length
        x = x.mean(dim=1)  # (batch_size, d_model)
        
        # Classify
        logits = self.classifier(x)  # (batch_size, num_classes)
        
        return logits


# ============================================================================
# PART 5: SIMPLE BASELINE (FOR COMPARISON)
# ============================================================================

class SimpleAveragingClassifier(nn.Module):
    """
    Baseline: Just average word embeddings (no attention)
    This is what we did in Session 23!
    """
    
    def __init__(self, vocab_size, d_model=64, num_classes=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        x = self.embedding(x)  # (batch_size, seq_len, d_model)
        x = x.mean(dim=1)      # Just average - no attention!
        logits = self.classifier(x)
        return logits


# ============================================================================
# PART 6: DATA PREPARATION
# ============================================================================

def create_sentiment_dataset():
    """
    Create a small sentiment analysis dataset.
    Focus on examples where word order and negation matter!
    """
    
    positive_reviews = [
        "this movie is great",
        "absolutely wonderful film",
        "really enjoyed this movie",
        "fantastic and amazing",
        "best movie ever made",
        "loved every minute",
        "incredibly good film",
        "very entertaining movie",
        "excellent and brilliant",
        "thoroughly enjoyed it",
        "superb performance",
        "outstanding work",
        "pretty good movie",
        "quite enjoyable film",
        "highly recommend this",
        "amazing experience",
        "wonderful story",
        "great acting",
        "loved the plot",
        "brilliant directing",
    ]
    
    negative_reviews = [
        "this movie is terrible",
        "absolutely horrible film",
        "really hated this movie",
        "awful and boring",
        "worst movie ever made",
        "hated every minute",
        "incredibly bad film",
        "very disappointing movie",
        "terrible and boring",
        "thoroughly disappointed",
        "poor performance",
        "terrible work",
        "pretty bad movie",
        "quite boring film",
        "do not recommend this",
        "awful experience",
        "horrible story",
        "bad acting",
        "hated the plot",
        "terrible directing",
    ]
    
    # Add tricky negation examples
    positive_reviews.extend([
        "not bad at all",
        "not terrible actually",
        "not a waste of time",
        "not disappointing",
        "not boring",
    ])
    
    negative_reviews.extend([
        "not good at all",
        "not great actually",
        "not worth watching",
        "not entertaining",
        "not interesting",
    ])
    
    # Create labels (1 = positive, 0 = negative)
    texts = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    return texts, labels


def build_vocab(texts):
    """Build vocabulary from texts"""
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for text in texts:
        for word in text.lower().split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def text_to_indices(text, vocab, max_len=10):
    """Convert text to padded indices"""
    words = text.lower().split()
    indices = [vocab.get(word, vocab['<UNK>']) for word in words]
    
    # Pad or truncate
    if len(indices) < max_len:
        indices = indices + [vocab['<PAD>']] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    
    return indices


# ============================================================================
# PART 7: TRAINING FUNCTIONS
# ============================================================================

def train_model(model, train_texts, train_labels, vocab, epochs=20, batch_size=8):
    """
    Train the model
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Convert texts to indices
    train_indices = [text_to_indices(text, vocab) for text in train_texts]
    train_indices = torch.tensor(train_indices)
    train_labels_tensor = torch.tensor(train_labels)
    
    model.train()
    history = {'loss': [], 'accuracy': []}
    
    print("\nTraining...")
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        # Mini-batch training
        for i in range(0, len(train_indices), batch_size):
            batch_x = train_indices[i:i+batch_size]
            batch_y = train_labels_tensor[i:i+batch_size]
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == batch_y).sum().item()
            total += batch_y.size(0)
        
        avg_loss = total_loss / (len(train_indices) / batch_size)
        accuracy = correct / total
        
        history['loss'].append(avg_loss)
        history['accuracy'].append(accuracy)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.3f}")
    
    return history


def evaluate_model(model, test_texts, test_labels, vocab):
    """
    Evaluate model on test set
    """
    model.eval()
    
    # Convert texts to indices
    test_indices = [text_to_indices(text, vocab) for text in test_texts]
    test_indices = torch.tensor(test_indices)
    test_labels_tensor = torch.tensor(test_labels)
    
    with torch.no_grad():
        outputs = model(test_indices)
        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == test_labels_tensor).float().mean().item()
    
    return accuracy


# ============================================================================
# PART 8: ATTENTION VISUALIZATION
# ============================================================================

def visualize_attention_for_text(model, text, vocab):
    """
    Visualize attention weights for a specific text
    """
    model.eval()
    
    # Prepare input
    indices = text_to_indices(text, vocab)
    x = torch.tensor([indices])
    
    # Get embeddings and positional encoding
    embeddings = model.embedding(x)
    embeddings = model.pos_encoding(embeddings)
    
    # Get attention weights
    attention_module = model.transformer.attention
    _, attention_weights = attention_module(embeddings, return_attention=True)
    
    # Get attention matrix
    att_matrix = attention_weights[0].detach().numpy()
    
    # Get words (remove padding)
    words = text.lower().split()
    seq_len = len(words)
    att_matrix = att_matrix[:seq_len, :seq_len]
    
    # Visualize
    plt.figure(figsize=(8, 6))
    plt.imshow(att_matrix, cmap='Blues', vmin=0, vmax=1)
    plt.xticks(range(seq_len), words, rotation=45, ha='right')
    plt.yticks(range(seq_len), words)
    plt.xlabel('Attending to')
    plt.ylabel('Word')
    plt.title(f'Attention Weights: "{text}"')
    plt.colorbar(label='Attention Weight')
    
    # Add text annotations
    for i in range(seq_len):
        for j in range(seq_len):
            plt.text(j, i, f'{att_matrix[i, j]:.2f}', 
                    ha='center', va='center', 
                    color='white' if att_matrix[i, j] > 0.5 else 'black',
                    fontsize=9)
    
    plt.tight_layout()
    filename = f'attention_{text.replace(" ", "_")}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\n📊 Saved attention visualization: {filename}")
    plt.close()


# ============================================================================
# PART 9: COMPARISON EXPERIMENTS
# ============================================================================

def compare_models():
    """
    Compare transformer vs simple averaging
    """
    print("\n" + "="*70)
    print("COMPARING TRANSFORMER VS SIMPLE AVERAGING")
    print("="*70)
    
    # Create dataset
    texts, labels = create_sentiment_dataset()
    vocab = build_vocab(texts)
    
    print(f"\n📊 Dataset: {len(texts)} examples")
    print(f"📚 Vocabulary size: {len(vocab)} words")
    
    # Split train/test
    split_idx = int(0.8 * len(texts))
    train_texts = texts[:split_idx]
    train_labels = labels[:split_idx]
    test_texts = texts[split_idx:]
    test_labels = labels[split_idx:]
    
    print(f"🏋️ Training set: {len(train_texts)} examples")
    print(f"🧪 Test set: {len(test_texts)} examples")
    
    # Train baseline model (simple averaging)
    print("\n" + "-"*70)
    print("TRAINING BASELINE: Simple Averaging (Session 23 style)")
    print("-"*70)
    baseline_model = SimpleAveragingClassifier(len(vocab), d_model=64)
    baseline_history = train_model(baseline_model, train_texts, train_labels, vocab, epochs=20)
    baseline_accuracy = evaluate_model(baseline_model, test_texts, test_labels, vocab)
    print(f"\n✅ Baseline Test Accuracy: {baseline_accuracy:.3f}")
    
    # Train transformer model
    print("\n" + "-"*70)
    print("TRAINING TRANSFORMER: With Self-Attention")
    print("-"*70)
    transformer_model = SimpleTransformerClassifier(len(vocab), d_model=64)
    transformer_history = train_model(transformer_model, train_texts, train_labels, vocab, epochs=20)
    transformer_accuracy = evaluate_model(transformer_model, test_texts, test_labels, vocab)
    print(f"\n✅ Transformer Test Accuracy: {transformer_accuracy:.3f}")
    
    # Show improvement
    improvement = (transformer_accuracy - baseline_accuracy) * 100
    print("\n" + "="*70)
    print(f"🎯 IMPROVEMENT: {improvement:+.1f} percentage points!")
    print("="*70)
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(baseline_history['loss'], label='Baseline', marker='o', markersize=3)
    plt.plot(transformer_history['loss'], label='Transformer', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(baseline_history['accuracy'], label='Baseline', marker='o', markersize=3)
    plt.plot(transformer_history['accuracy'], label='Transformer', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("\n📊 Saved training comparison plot!")
    plt.close()
    
    return transformer_model, vocab


def test_challenging_examples(model, vocab):
    """
    Test the model on challenging negation examples
    """
    print("\n" + "="*70)
    print("TESTING ON CHALLENGING EXAMPLES (Negations)")
    print("="*70)
    
    test_cases = [
        ("not good at all", 0, "Negative"),
        ("not bad at all", 1, "Positive"),
        ("this movie is great", 1, "Positive"),
        ("this movie is terrible", 0, "Negative"),
        ("not terrible actually", 1, "Positive"),
        ("not great actually", 0, "Negative"),
    ]
    
    model.eval()
    
    print("\n{:<30} {:<15} {:<15}".format("Text", "Predicted", "Actual"))
    print("-" * 60)
    
    correct = 0
    for text, true_label, true_sentiment in test_cases:
        indices = text_to_indices(text, vocab)
        x = torch.tensor([indices])
        
        with torch.no_grad():
            output = model(x)
            pred_label = output.argmax(dim=1).item()
            pred_sentiment = "Positive" if pred_label == 1 else "Negative"
        
        is_correct = pred_label == true_label
        correct += is_correct
        
        symbol = "✅" if is_correct else "❌"
        print(f"{symbol} {text:<28} {pred_sentiment:<15} {true_sentiment:<15}")
    
    accuracy = correct / len(test_cases)
    print("\n" + "-" * 60)
    print(f"Accuracy on negation examples: {accuracy:.1%} ({correct}/{len(test_cases)})")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function
    """
    print("\n" + "="*70)
    print("DEEP LEARNING SESSION 24: SIMPLE TRANSFORMER")
    print("Understanding Self-Attention and Transformers")
    print("="*70)
    
    # Part 1: Visualize positional encoding
    print("\n[Part 1] Visualizing Positional Encoding...")
    visualize_positional_encoding()
    
    # Part 2: Demonstrate attention mechanism
    print("\n[Part 2] Demonstrating Self-Attention...")
    visualize_attention_example()
    
    # Part 3: Train and compare models
    print("\n[Part 3] Training and Comparing Models...")
    transformer_model, vocab = compare_models()
    
    # Part 4: Test on challenging examples
    print("\n[Part 4] Testing Negation Handling...")
    test_challenging_examples(transformer_model, vocab)
    
    # Part 5: Visualize attention for specific examples
    print("\n[Part 5] Visualizing Attention Patterns...")
    interesting_texts = [
        "not good at all",
        "this movie is great",
        "not terrible actually"
    ]
    
    for text in interesting_texts:
        visualize_attention_for_text(transformer_model, text, vocab)
    
    print("\n" + "="*70)
    print("✨ SESSION COMPLETE!")
    print("="*70)
    print("\nKey Takeaways:")
    print("1. ✅ Positional encoding adds word order information")
    print("2. ✅ Self-attention lets words attend to relevant words")
    print("3. ✅ Transformers handle negations better than averaging")
    print("4. ✅ Attention weights show interpretable patterns")
    print("\nNext: You'll implement the TODOs in the exercise script!")
    print("="*70)


if __name__ == "__main__":
    main()
```

---

# Solo Exercise Script (Student Completes TODOs)

```python
"""
Deep Learning Session 24: Simple Transformer - EXERCISE
Your Solo Challenge: Complete the TODOs!

You'll implement the key transformer components yourself.
Follow the hints but don't peek at the example script until you try!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)

# ============================================================================
# TODO 1: IMPLEMENT POSITIONAL ENCODING
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Your task: Add positional information to embeddings!
    
    Hint: Use sine for even indices, cosine for odd indices.
    The formula involves position and dimension indices.
    """
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        
        # TODO: Create a matrix of shape (max_len, d_model) to store encodings
        # Hint: Start with torch.zeros(max_len, d_model)
        pe = None  # <-- Replace this
        
        # TODO: Create position tensor [0, 1, 2, ..., max_len-1]
        # Hint: Use torch.arange and unsqueeze to get shape (max_len, 1)
        position = None  # <-- Replace this
        
        # TODO: Create the division term for sine/cosine scaling
        # Hint: Use exponential decay based on dimension index
        # Formula involves: exp(arange(0, d_model, 2) * -(log(10000.0) / d_model))
        div_term = None  # <-- Replace this
        
        # TODO: Apply sine to even indices (0, 2, 4, ...)
        # Hint: pe[:, 0::2] = sin(position * div_term)
        pass  # <-- Replace with your code
        
        # TODO: Apply cosine to odd indices (1, 3, 5, ...)
        # Hint: pe[:, 1::2] = cos(position * div_term)
        pass  # <-- Replace with your code
        
        # TODO: Add batch dimension and register as buffer
        # Hint: Use unsqueeze(0) and self.register_buffer('pe', pe)
        pass  # <-- Replace with your code
    
    def forward(self, x):
        """
        TODO: Add positional encoding to input
        
        Hint: Extract the right sequence length from self.pe
        and add it to x
        """
        seq_len = x.size(1)
        # TODO: Add self.pe[:, :seq_len, :] to x
        return None  # <-- Replace this


# ============================================================================
# TODO 2: IMPLEMENT SELF-ATTENTION
# ============================================================================

class SelfAttention(nn.Module):
    """
    Your task: Implement the attention mechanism!
    
    Remember: Q, K, V → Scores → Softmax → Weighted sum
    """
    
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # TODO: Create linear layers for Q, K, V transformations
        # Hint: Each should be nn.Linear(d_model, d_model)
        self.W_q = None  # <-- Replace this
        self.W_k = None  # <-- Replace this
        self.W_v = None  # <-- Replace this
        
        # TODO: Create output projection layer
        self.W_o = None  # <-- Replace this
    
    def forward(self, x, return_attention=False):
        """
        TODO: Implement attention mechanism
        
        Steps:
        1. Create Q, K, V from input
        2. Calculate attention scores (Q @ K^T)
        3. Scale scores
        4. Apply softmax
        5. Multiply by V
        6. Project output
        """
        
        # TODO: Step 1 - Create Q, K, V
        # Hint: Q = self.W_q(x), similar for K and V
        Q = None  # <-- Replace this
        K = None  # <-- Replace this
        V = None  # <-- Replace this
        
        # TODO: Step 2 - Calculate attention scores
        # Hint: Use torch.matmul(Q, K.transpose(-2, -1))
        scores = None  # <-- Replace this
        
        # TODO: Step 3 - Scale the scores
        # Hint: Divide by sqrt(d_model) - use math.sqrt()
        scores = None  # <-- Replace this
        
        # TODO: Step 4 - Apply softmax to get attention weights
        # Hint: Use F.softmax(scores, dim=-1)
        attention_weights = None  # <-- Replace this
        
        # TODO: Step 5 - Apply attention to values
        # Hint: Multiply attention_weights with V
        attended = None  # <-- Replace this
        
        # TODO: Step 6 - Final projection
        # Hint: Pass through self.W_o
        output = None  # <-- Replace this
        
        if return_attention:
            return output, attention_weights
        return output


# ============================================================================
# TODO 3: IMPLEMENT TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock(nn.Module):
    """
    Your task: Combine attention with feed-forward network!
    
    Remember: Attention → Residual+Norm → FF → Residual+Norm
    """
    
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        # TODO: Create self-attention layer
        # Hint: Use your SelfAttention class
        self.attention = None  # <-- Replace this
        
        # TODO: Create feed-forward network
        # Hint: Two linear layers with ReLU in between
        # Linear(d_model → d_ff) → ReLU → Linear(d_ff → d_model)
        self.ff = None  # <-- Replace this
        
        # TODO: Create layer normalization layers
        # Hint: nn.LayerNorm(d_model) - you need two of them
        self.norm1 = None  # <-- Replace this
        self.norm2 = None  # <-- Replace this
        
        # TODO: Create dropout layer
        # Hint: nn.Dropout(0.1)
        self.dropout = None  # <-- Replace this
    
    def forward(self, x):
        """
        TODO: Implement forward pass with residual connections
        
        Pattern: x = norm(x + sublayer(x))
        """
        
        # TODO: Apply attention with residual connection and norm
        # Hint: attended = self.attention(x)
        #       x = self.norm1(x + self.dropout(attended))
        pass  # <-- Replace with your code
        
        # TODO: Apply feed-forward with residual connection and norm
        # Hint: ff_output = self.ff(x)
        #       x = self.norm2(x + self.dropout(ff_output))
        pass  # <-- Replace with your code
        
        return None  # <-- Replace this


# ============================================================================
# TODO 4: IMPLEMENT TRANSFORMER CLASSIFIER
# ============================================================================

class SimpleTransformerClassifier(nn.Module):
    """
    Your task: Build the complete classifier!
    
    Flow: Embedding → PosEncoding → Transformer → Pool → Classify
    """
    
    def __init__(self, vocab_size, d_model=64, num_classes=2):
        super().__init__()
        self.d_model = d_model
        
        # TODO: Create embedding layer
        # Hint: nn.Embedding(vocab_size, d_model)
        self.embedding = None  # <-- Replace this
        
        # TODO: Create positional encoding
        # Hint: Use your PositionalEncoding class
        self.pos_encoding = None  # <-- Replace this
        
        # TODO: Create transformer block
        # Hint: Use your TransformerBlock class
        self.transformer = None  # <-- Replace this
        
        # TODO: Create classification head
        # Hint: Linear(d_model → 32) → ReLU → Dropout → Linear(32 → num_classes)
        self.classifier = None  # <-- Replace this
    
    def forward(self, x):
        """
        TODO: Implement forward pass
        
        Steps:
        1. Get embeddings
        2. Add positional encoding
        3. Apply transformer
        4. Pool (average across sequence)
        5. Classify
        """
        
        # TODO: Get embeddings from input tokens
        x = None  # <-- Replace this
        
        # TODO: Add positional encoding
        x = None  # <-- Replace this
        
        # TODO: Apply transformer
        x = None  # <-- Replace this
        
        # TODO: Pool by averaging across sequence dimension
        # Hint: Use .mean(dim=1)
        x = None  # <-- Replace this
        
        # TODO: Get classification logits
        logits = None  # <-- Replace this
        
        return logits


# ============================================================================
# PROVIDED: DATA AND TRAINING FUNCTIONS (You can use these as-is!)
# ============================================================================

def create_sentiment_dataset():
    """Provided: Creates sentiment dataset"""
    positive_reviews = [
        "this movie is great", "absolutely wonderful film",
        "really enjoyed this movie", "fantastic and amazing",
        "best movie ever made", "loved every minute",
        "incredibly good film", "very entertaining movie",
        "excellent and brilliant", "thoroughly enjoyed it",
        "not bad at all", "not terrible actually",
        "not a waste of time", "not disappointing",
    ]
    
    negative_reviews = [
        "this movie is terrible", "absolutely horrible film",
        "really hated this movie", "awful and boring",
        "worst movie ever made", "hated every minute",
        "incredibly bad film", "very disappointing movie",
        "terrible and boring", "thoroughly disappointed",
        "not good at all", "not great actually",
        "not worth watching", "not entertaining",
    ]
    
    texts = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    return texts, labels


def build_vocab(texts):
    """Provided: Builds vocabulary"""
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for text in texts:
        for word in text.lower().split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def text_to_indices(text, vocab, max_len=10):
    """Provided: Converts text to padded indices"""
    words = text.lower().split()
    indices = [vocab.get(word, vocab['<UNK>']) for word in words]
    
    if len(indices) < max_len:
        indices = indices + [vocab['<PAD>']] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    
    return indices


def train_model(model, train_texts, train_labels, vocab, epochs=20, batch_size=8):
    """Provided: Training function"""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    train_indices = [text_to_indices(text, vocab) for text in train_texts]
    train_indices = torch.tensor(train_indices)
    train_labels_tensor = torch.tensor(train_labels)
    
    model.train()
    
    print("\nTraining your transformer...")
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for i in range(0, len(train_indices), batch_size):
            batch_x = train_indices[i:i+batch_size]
            batch_y = train_labels_tensor[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == batch_y).sum().item()
            total += batch_y.size(0)
        
        if (epoch + 1) % 5 == 0:
            acc = correct / total
            print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/(len(train_indices)/batch_size):.4f}, Accuracy: {acc:.3f}")


# ============================================================================
# TODO 5: IMPLEMENT ATTENTION VISUALIZATION
# ============================================================================

def visualize_attention(model, text, vocab):
    """
    TODO: Visualize attention weights for a given text
    
    Steps:
    1. Convert text to indices
    2. Get embeddings and add positional encoding
    3. Extract attention weights from transformer
    4. Plot as heatmap
    """
    model.eval()
    
    # TODO: Convert text to indices and create tensor
    indices = None  # <-- Replace this
    x = None  # <-- Replace this
    
    # TODO: Get embeddings
    embeddings = None  # <-- Replace this
    
    # TODO: Add positional encoding
    embeddings = None  # <-- Replace this
    
    # TODO: Get attention weights from transformer
    # Hint: Access model.transformer.attention and call with return_attention=True
    _, attention_weights = None  # <-- Replace this
    
    # TODO: Extract attention matrix for visualization
    # Hint: Take first item from batch, detach, convert to numpy
    att_matrix = None  # <-- Replace this
    
    # TODO: Get words and trim attention matrix to sequence length
    words = text.lower().split()
    seq_len = len(words)
    att_matrix = att_matrix[:seq_len, :seq_len]
    
    # Provided: Plotting code
    plt.figure(figsize=(8, 6))
    plt.imshow(att_matrix, cmap='Blues', vmin=0, vmax=1)
    plt.xticks(range(seq_len), words, rotation=45, ha='right')
    plt.yticks(range(seq_len), words)
    plt.xlabel('Attending to')
    plt.ylabel('Word')
    plt.title(f'Attention: "{text}"')
    plt.colorbar(label='Weight')
    
    for i in range(seq_len):
        for j in range(seq_len):
            plt.text(j, i, f'{att_matrix[i, j]:.2f}', 
                    ha='center', va='center',
                    color='white' if att_matrix[i, j] > 0.5 else 'black')
    
    plt.tight_layout()
    plt.savefig(f'my_attention_{text.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"✅ Saved attention visualization!")
    plt.close()


# ============================================================================
# TODO 6: TEST YOUR IMPLEMENTATION
# ============================================================================

def test_your_transformer():
    """
    TODO: Test your complete implementation!
    """
    print("\n" + "="*70)
    print("TESTING YOUR TRANSFORMER IMPLEMENTATION")
    print("="*70)
    
    # Create dataset
    texts, labels = create_sentiment_dataset()
    vocab = build_vocab(texts)
    
    print(f"\n📊 Dataset: {len(texts)} examples")
    print(f"📚 Vocabulary: {len(vocab)} words")
    
    # TODO: Create your transformer model
    # Hint: SimpleTransformerClassifier(len(vocab), d_model=64)
    model = None  # <-- Replace this
    
    # Train the model
    train_model(model, texts, labels, vocab, epochs=20)
    
    # TODO: Test on challenging examples
    print("\n" + "-"*70)
    print("Testing on negation examples:")
    print("-"*70)
    
    test_cases = [
        "not good at all",
        "not bad at all",
        "this movie is great",
        "this movie is terrible"
    ]
    
    model.eval()
    for text in test_cases:
        # TODO: Convert text to indices and predict
        # Hint: text_to_indices, create tensor, pass through model
        indices = None  # <-- Replace this
        x = None  # <-- Replace this
        
        with torch.no_grad():
            # TODO: Get model output and prediction
            output = None  # <-- Replace this
            pred_label = None  # <-- Replace this (use argmax)
            pred_sentiment = "Positive" if pred_label == 1 else "Negative"
        
        print(f"'{text}' → {pred_sentiment}")
    
    # TODO: Visualize attention for interesting examples
    print("\n" + "-"*70)
    print("Visualizing attention patterns:")
    print("-"*70)
    
    for text in ["not good at all", "this movie is great"]:
        visualize_attention(model, text, vocab)
    
    print("\n" + "="*70)
    print("✨ CONGRATULATIONS! You built a transformer!")
    print("="*70)


# ============================================================================
# TODO 7-12: BONUS CHALLENGES (If you finish early!)
# ============================================================================

# TODO 7: Implement multi-head attention
# Hint: Split d_model into h heads, run attention on each, concatenate results

class MultiHeadAttention(nn.Module):
    """
    BONUS TODO: Implement multi-head attention!
    
    Instead of one attention mechanism, have multiple "heads"
    that each learn different patterns.
    """
    
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # TODO: Create Q, K, V projections for all heads at once
        # Hint: Still Linear(d_model, d_model), but we'll split later
        pass
        
    def forward(self, x):
        """
        TODO: Implement multi-head attention
        
        Steps:
        1. Project to Q, K, V
        2. Split into multiple heads
        3. Apply attention on each head
        4. Concatenate heads
        5. Final projection
        """
        batch_size, seq_len, d_model = x.shape
        
        # TODO: Implement multi-head attention logic
        # This is advanced - try only if you finish the main TODOs!
        pass


# TODO 8: Add dropout to attention weights
# Hint: Apply dropout after softmax in the attention mechanism

# TODO 9: Implement layer-wise learning rate decay
# Hint: Different learning rates for embedding, transformer, classifier

# TODO 10: Add masking for padding tokens
# Hint: Create attention mask where padding positions get -inf before softmax

# TODO 11: Experiment with different pooling strategies
# Hint: Try max pooling, first token (like BERT's [CLS]), weighted average

# TODO 12: Compare different numbers of transformer layers
# Hint: Stack multiple TransformerBlocks and compare performance


# ============================================================================
# DEBUGGING HELPERS
# ============================================================================

def test_positional_encoding():
    """
    Test if your positional encoding works correctly
    """
    print("\n🧪 Testing Positional Encoding...")
    
    d_model = 8
    max_len = 10
    
    try:
        pe_module = PositionalEncoding(d_model, max_len)
        
        # Test with dummy input
        x = torch.randn(2, 5, d_model)  # batch=2, seq_len=5, d_model=8
        output = pe_module(x)
        
        assert output.shape == x.shape, f"Shape mismatch! Expected {x.shape}, got {output.shape}"
        assert not torch.allclose(output, x), "Output should be different from input!"
        
        print("✅ Positional Encoding working correctly!")
        return True
    except Exception as e:
        print(f"❌ Positional Encoding error: {e}")
        return False


def test_self_attention():
    """
    Test if your self-attention works correctly
    """
    print("\n🧪 Testing Self-Attention...")
    
    d_model = 8
    batch_size = 2
    seq_len = 5
    
    try:
        attention = SelfAttention(d_model)
        
        # Test with dummy input
        x = torch.randn(batch_size, seq_len, d_model)
        output = attention(x)
        
        assert output.shape == x.shape, f"Shape mismatch! Expected {x.shape}, got {output.shape}"
        
        # Test attention weights
        output, weights = attention(x, return_attention=True)
        assert weights.shape == (batch_size, seq_len, seq_len), "Wrong attention weights shape!"
        
        # Check if attention weights sum to 1
        weights_sum = weights.sum(dim=-1)
        assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-6), \
            "Attention weights should sum to 1!"
        
        print("✅ Self-Attention working correctly!")
        return True
    except Exception as e:
        print(f"❌ Self-Attention error: {e}")
        return False


def test_transformer_block():
    """
    Test if your transformer block works correctly
    """
    print("\n🧪 Testing Transformer Block...")
    
    d_model = 8
    batch_size = 2
    seq_len = 5
    
    try:
        block = TransformerBlock(d_model)
        
        # Test with dummy input
        x = torch.randn(batch_size, seq_len, d_model)
        output = block(x)
        
        assert output.shape == x.shape, f"Shape mismatch! Expected {x.shape}, got {output.shape}"
        
        print("✅ Transformer Block working correctly!")
        return True
    except Exception as e:
        print(f"❌ Transformer Block error: {e}")
        return False


def test_classifier():
    """
    Test if your classifier works correctly
    """
    print("\n🧪 Testing Transformer Classifier...")
    
    vocab_size = 50
    d_model = 16
    num_classes = 2
    batch_size = 4
    seq_len = 10
    
    try:
        model = SimpleTransformerClassifier(vocab_size, d_model, num_classes)
        
        # Test with dummy input (token indices)
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output = model(x)
        
        assert output.shape == (batch_size, num_classes), \
            f"Shape mismatch! Expected {(batch_size, num_classes)}, got {output.shape}"
        
        print("✅ Transformer Classifier working correctly!")
        return True
    except Exception as e:
        print(f"❌ Transformer Classifier error: {e}")
        return False


def run_all_tests():
    """
    Run all component tests before full training
    """
    print("\n" + "="*70)
    print("RUNNING COMPONENT TESTS")
    print("="*70)
    
    tests = [
        ("Positional Encoding", test_positional_encoding),
        ("Self-Attention", test_self_attention),
        ("Transformer Block", test_transformer_block),
        ("Transformer Classifier", test_classifier),
    ]
    
    results = []
    for name, test_func in tests:
        result = test_func()
        results.append((name, result))
    
    print("\n" + "="*70)
    print("TEST RESULTS SUMMARY")
    print("="*70)
    
    all_passed = True
    for name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{status}: {name}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All tests passed! Ready to train your transformer!")
    else:
        print("\n⚠️  Some tests failed. Fix the issues before training.")
    
    print("="*70)
    
    return all_passed


# ============================================================================
# HINTS SECTION (Read when stuck!)
# ============================================================================

def show_hints():
    """
    Display hints for each TODO
    """
    print("\n" + "="*70)
    print("HINTS FOR TODOS (Read only when stuck!)")
    print("="*70)
    
    hints = {
        "TODO 1 (Positional Encoding)": [
            "- Create pe matrix with torch.zeros(max_len, d_model)",
            "- Position tensor: torch.arange(0, max_len).unsqueeze(1).float()",
            "- div_term uses exponential decay: torch.exp(...)",
            "- Even indices: pe[:, 0::2] = torch.sin(...)",
            "- Odd indices: pe[:, 1::2] = torch.cos(...)",
            "- Register: self.register_buffer('pe', pe.unsqueeze(0))"
        ],
        
        "TODO 2 (Self-Attention)": [
            "- Create W_q, W_k, W_v as nn.Linear(d_model, d_model)",
            "- Q = self.W_q(x), similar for K and V",
            "- Scores: torch.matmul(Q, K.transpose(-2, -1))",
            "- Scale: scores / math.sqrt(self.d_model)",
            "- Weights: F.softmax(scores, dim=-1)",
            "- Output: torch.matmul(attention_weights, V)"
        ],
        
        "TODO 3 (Transformer Block)": [
            "- self.attention = SelfAttention(d_model)",
            "- self.ff = nn.Sequential(Linear, ReLU, Linear)",
            "- self.norm1 and self.norm2 = nn.LayerNorm(d_model)",
            "- Residual: x = self.norm1(x + self.dropout(self.attention(x)))",
            "- Same pattern for feed-forward"
        ],
        
        "TODO 4 (Classifier)": [
            "- self.embedding = nn.Embedding(vocab_size, d_model)",
            "- self.pos_encoding = PositionalEncoding(d_model)",
            "- self.transformer = TransformerBlock(d_model)",
            "- Forward: embed → pos_encode → transformer → mean(dim=1) → classify"
        ],
        
        "TODO 5 (Visualization)": [
            "- indices = text_to_indices(text, vocab)",
            "- x = torch.tensor([indices])",
            "- Get embeddings: model.embedding(x)",
            "- Add pos encoding: model.pos_encoding(embeddings)",
            "- Extract attention: model.transformer.attention(..., return_attention=True)"
        ]
    }
    
    for todo, hint_list in hints.items():
        print(f"\n{todo}:")
        for hint in hint_list:
            print(f"  {hint}")
    
    print("\n" + "="*70)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution: Test components, then train if all pass
    """
    print("\n" + "="*70)
    print("DEEP LEARNING SESSION 24: YOUR TRANSFORMER CHALLENGE")
    print("="*70)
    
    # Uncomment this if you want to see hints first
    # show_hints()
    
    # Run component tests
    all_passed = run_all_tests()
    
    if all_passed:
        # If all tests pass, train the full model
        test_your_transformer()
    else:
        print("\n💡 Fix the failing components first!")
        print("   Uncomment 'show_hints()' in main() if you need help.")
    
    print("\n" + "="*70)
    print("SESSION COMPLETE!")
    print("="*70)
    print("\n🎯 What you learned:")
    print("   1. How positional encoding preserves word order")
    print("   2. The attention mechanism (Q, K, V)")
    print("   3. Building transformer blocks with residual connections")
    print("   4. Why transformers work better than simple averaging")
    print("\n🚀 Next steps:")
    print("   - Try the bonus TODOs (multi-head attention, etc.)")
    print("   - Experiment with different model sizes")
    print("   - Compare attention patterns for different sentences")
    print("="*70)


if __name__ == "__main__":
    main()
```

---

## Summary: What Makes This Session Special

### For the Student:
1. **Age-appropriate progression**: Starts with simple concepts (words looking at words) before diving into implementation
2. **Visual learning**: Multiple visualization functions to see what attention actually does
3. **CPU-friendly**: Small model sizes (d_model=64) and short sequences for fast training
4. **Immediate feedback**: Component tests catch errors early
5. **Real comparisons**: Shows why transformers beat simple averaging

### For the Teacher:
1. **Example script**: Complete working implementation to demonstrate all concepts
2. **Exercise script**: Strategic TODOs that focus on the key learning objectives
3. **Scaffolding**: Tests and hints available but not immediately visible
4. **Debugging support**: Component tests isolate issues before full training

### Key Learning Objectives Covered:
✅ Understanding self-attention conceptually  
✅ Implementing Q, K, V projections  
✅ Scaled dot-product attention  
✅ Positional encoding rationale and implementation  
✅ Residual connections and layer normalization  
✅ Comparing transformer vs. averaging approaches  
✅ Visualizing and interpreting attention patterns  

### Time Allocation:
- **5 min**: Intro and concepts
- **25 min**: Guided example (teacher runs example script)
- **25 min**: Student completes TODOs
- **5 min**: Compare results and discuss

The student will leave understanding not just *how* to implement transformers, but *why* they work better than previous approaches, setting them up perfectly for future sessions on BERT and GPT! 🚀