import os
from datasets import load_dataset

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Download & Process Wikipedia (Simple English)
    # ---------------------------------------------------------
    wiki_path = "data/wiki_sentences.txt"
    if not os.path.exists(wiki_path):
        print("Downloading Simple Wikipedia...")
        ds_wiki = load_dataset("pszemraj/simple_wikipedia", split="train", streaming=True)
        sentences = []
        for ex in ds_wiki:
            # Split by period followed by space
            parts = ex["text"].split(". ")
            for part in parts:
                clean_s = part.replace("\n", " ").replace("\r", " ").strip()
                if clean_s:
                    sentences.append(clean_s)
                if len(sentences) >= 50000:
                    break
            if len(sentences) >= 50000:
                break
        
        with open(wiki_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sentences))
        print(f"Simple Wikipedia saved to {wiki_path} ({len(sentences)} sentences).")
    else:
        print(f"{wiki_path} already exists. Skipping.")

    # ---------------------------------------------------------
    # 2. Download & Process Financial PhraseBank (AllAgree)
    # ---------------------------------------------------------
    phrasebank_path = "data/Sentences_AllAgree.txt"
    if not os.path.exists(phrasebank_path):
        print("Downloading Financial PhraseBank (FinanceMTEB/financial_phrasebank)...")
        ds_pb = load_dataset("FinanceMTEB/financial_phrasebank", "default")
        
        label_map = {0: "negative", 1: "neutral", 2: "positive"}
        samples = []
        
        # Combine both splits to reconstruct the AllAgree dataset
        for split in ["train", "test"]:
            for ex in ds_pb[split]:
                text = ex["text"].replace("\n", " ").replace("\r", " ").strip()
                label_name = label_map[ex["label"]]
                samples.append(f"{text}@{label_name}")
                
        with open(phrasebank_path, "w", encoding="latin-1") as f:
            f.write("\n".join(samples) + "\n")
        print(f"Financial PhraseBank saved to {phrasebank_path} ({len(samples)} samples).")
    else:
        print(f"{phrasebank_path} already exists. Skipping.")

if __name__ == "__main__":
    main()
