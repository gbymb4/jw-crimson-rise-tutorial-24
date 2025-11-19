# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 15:50:47 2025

@author: taske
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