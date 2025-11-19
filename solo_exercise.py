# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 16:12:21 2025

@author: taske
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