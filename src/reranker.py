"""Cross-encoder reranker (task C-M3): scores (question, passage) pairs with the fine-tuned
DistilBERT. Same settings as Hajar's notebooks: max_length=512, truncation=True."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class Reranker:
    def __init__(self, model_dir, device=None, max_length=512, batch_size=32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.batch_size = batch_size

    @torch.no_grad()
    def score_pairs(self, questions, passages):
        """One relevance score per (question, passage) pair: probability of class 1."""
        if len(questions) != len(passages):
            raise ValueError("questions and passages must have the same length")
        scores = []
        for start in range(0, len(passages), self.batch_size):
            enc = self.tokenizer(
                list(questions[start:start + self.batch_size]),
                list(passages[start:start + self.batch_size]),
                truncation=True, padding=True, max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            probs = self.model(**enc).logits.softmax(dim=-1)[:, 1]
            scores.extend(probs.cpu().tolist())
        return scores

    def score(self, question, passages):
        """Scores of several passages for one question."""
        return self.score_pairs([question] * len(passages), passages)


def rerank(candidates, scores):
    """Candidates sorted by score, best first. Stable: ties keep the retrieval order."""
    if len(candidates) != len(scores):
        raise ValueError("one score per candidate is needed")
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order]
