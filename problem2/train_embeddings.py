import sys, os, json, re, time
from datetime import datetime, timezone

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEFAULT_EPOCHS = 50
DEFAULT_BATCH = 32
VOCAB_SIZE_LIMIT = 5000
HIDDEN_DIM = 128
EMBED_DIM = 64


def get_iso_utc_timestamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def clean_text(text):
    if not text:
        return []
    
    text = text.lower()
    text = re.sub(r'[^a-z ]+', ' ', text)  # Remove non-alphabetic characters except spaces
    words = text.split()  # Split into words
    words = [w for w in words if len(w) > 1]  # Remove very short words (< 2 characters)
    return words


def load_papers_get_abstracts(papers_json_path):
    with open(papers_json_path, 'r') as f:
        papers = json.load(f)

    aid_abstracts = {}
    for paper in papers:
        abstract = paper.get('abstract', '')
        cleaned_abstract = clean_text(abstract)
        aid_abstracts[paper['arxiv_id']] = cleaned_abstract

    full_abstracts = " ".join([" ".join(w) for w in aid_abstracts.values()])
    return aid_abstracts, full_abstracts


def build_vocabulary(full_abstracts, top_n_limit):
    if not full_abstracts:
        return {}
    
    word_counter = {}
    words = full_abstracts.lower().split()
    for word in words:
        word_counter[word] = word_counter.get(word, 0) + 1
    
    sorted_words = sorted(word_counter.items(), key=lambda item: item[1], reverse=True)
    top_n_words = sorted_words[:top_n_limit]

    vocab = {"UNK": 0}
    vocab.update({word: idx for idx, (word, _) in enumerate(top_n_words, start=1)})
    return vocab


def abstract_to_sequence(abstract, vocab, max_length=100):
    seq = [vocab.get(word, 0) for word in abstract]
    # print(len(seq))
    if len(seq) > max_length:
        seq = seq[:max_length]  # Truncate to max_length
    else:
        seq += [0] * (max_length - len(seq))  # Pad with UNK token
    return seq


def sequence_to_bow(seq, vocab_size):
    bow = torch.zeros(vocab_size, dtype=torch.float32)
    for idx in seq:
        if idx != 0:
            bow[idx] = 1.0
    return bow


# Encode all abstracts to BoW tensors
class BoWDataset(Dataset):
    def __init__(self, aid_abstracts, vocab, vocab_size, seq_max_length=100):
        self.items = []
        for aid, abstract in aid_abstracts.items():
            seq = abstract_to_sequence(abstract, vocab, seq_max_length)
            bow = sequence_to_bow(seq, vocab_size)
            self.items.append((aid, bow))
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        return self.items[idx]


class TextAutoencoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim, embedding_dim):
        super().__init__()
        # Encoder: vocab_size → hidden_dim → embedding_dim
        self.encoder = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Decoder: embedding_dim → hidden_dim → vocab_size  
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vocab_size),
            nn.Sigmoid()  # Output probabilities
        )
    
    def forward(self, x):
        # Encode to bottleneck
        embedding = self.encoder(x)
        # Decode back to vocabulary space
        reconstruction = self.decoder(embedding)
        return reconstruction, embedding
    
    
def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters())


def setup_training(vocab_size, hidden_dim, embed_dim):
    model = TextAutoencoder(vocab_size, hidden_dim, embed_dim)

    total_params = count_params(model)
    print(f"Model architecture: {vocab_size} → {hidden_dim} → {embed_dim} → {hidden_dim} → {vocab_size}")
    print(f"Total parameters: {total_params}")
    if total_params > 2_000_000:
        print("ERROR: parameter count exceeds 2,000,000")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    return model, device, criterion, optimizer, total_params


def train_epochs(model, device, loader, dataset_size, criterion, optimizer, epochs):
    last_loss = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for _, bow in loader:
            bow = bow.to(device)
            optimizer.zero_grad()
            reconstruction, embedding = model(bow)
            loss = criterion(reconstruction, bow)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bow.size(0)
        epoch_loss = total_loss / dataset_size
        last_loss = epoch_loss
        print(f"Epoch {ep}/{epochs}, Loss: {epoch_loss:.4f}")
    dur = time.time() - t0
    print(f"Training complete in {dur:.1f} seconds")
    return float(last_loss)


# argv: python train_embeddings.py <input_papers.json> <output_dir> [--epochs 50] [--batch_size 32]
def parse_args(argv):
    if len(argv) < 3:
        print("Usage: python train_embeddings.py <input_papers.json> <output_dir> [--epochs 50] [--batch_size 32]")
        sys.exit(1)

    input_file = argv[1]
    output_dir = argv[2]
    epochs = DEFAULT_EPOCHS
    batch_size = DEFAULT_BATCH

    # Parse optional arguments
    try:
        for i in range(3, len(argv)):
            if argv[i] == "--epochs":
                epochs = int(argv[i + 1])
            elif argv[i] == "--batch_size":
                batch_size = int(argv[i + 1])
    except (ValueError, IndexError):
        print("Error: Invalid arguments")
        sys.exit(1)

    return input_file, output_dir, epochs, batch_size


def main():
    input_file, output_dir, epochs, batch_size = parse_args(sys.argv)

    os.makedirs(output_dir, exist_ok=True)

    aid_abstracts, full_abstracts = load_papers_get_abstracts(input_file)

    vocab_to_idx = build_vocabulary(full_abstracts, VOCAB_SIZE_LIMIT)
    vocab_size = len(vocab_to_idx)

    # print(f"Vocabulary size: {len(vocab)}")
    # print(f"Sample vocabulary: {list(vocab.items())[:50]}")

    dataset = BoWDataset(aid_abstracts, vocab_to_idx, vocab_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model, device, criterion, optimizer, total_params = setup_training(vocab_size, HIDDEN_DIM, EMBED_DIM)

    start_time = get_iso_utc_timestamp()
    final_loss = train_epochs(model, device, loader, len(dataset), criterion, optimizer, epochs)
    end_time = get_iso_utc_timestamp()

    # save model.pth
    model_path = os.path.join(output_dir, "model.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_to_idx': vocab_to_idx,
        'model_config': {
            'vocab_size': vocab_size,
            'hidden_dim': HIDDEN_DIM,
            'embedding_dim': EMBED_DIM
        }
    }, model_path)

    # save embeddings.json
    embeddings_path = os.path.join(output_dir, "embeddings.json")
    model.eval()
    embeddings = []
    with torch.no_grad():
        for aid, bow in dataset:
            bow = bow.to(device)
            reconstruction, embedding = model(bow)
            loss = criterion(reconstruction, bow).item()
            embeddings.append({
                "arxiv_id": aid,
                "embedding": embedding.squeeze(0).cpu().tolist(),
                "reconstruction_loss": loss
            })
    with open(embeddings_path, "w", encoding="utf-8") as f:
        json.dump(embeddings, f, ensure_ascii=False, indent=2)

    # save vocabulary.json
    vocab_path = os.path.join(output_dir, "vocabulary.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({
            "vocab_to_idx": vocab_to_idx,
            "idx_to_vocab": {str(idx): word for word, idx in vocab_to_idx.items()},
            "vocab_size": vocab_size,
            "total_words": len(full_abstracts.split())
        }, f, ensure_ascii=False, indent=2)

    # save training_log.json
    training_log_path = os.path.join(output_dir, "training_log.json")
    with open(training_log_path, "w", encoding="utf-8") as f:
        json.dump({
            "start_time": start_time,
            "end_time": end_time,
            "epochs": epochs,
            "final_loss": final_loss,
            "total_parameters": total_params,
            "papers_processed": len(aid_abstracts),
            "embedding_dimension": EMBED_DIM
        }, f, ensure_ascii=False, indent=2)
    
    print(f"Model, embeddings, vocabulary, and training log saved to {output_dir}")


if __name__ == "__main__":
    main()