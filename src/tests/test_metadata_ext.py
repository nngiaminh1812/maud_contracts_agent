import json
from src.rag.metadata_extractor import preprocess_and_section

def main():
    # 1. Load the mock contract
    with open("./data/contracts/contract_0.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    print("=== ORIGINAL TEXT LENGTH ===")
    print(f"{len(raw_text)} characters\n")

    # 2. Run our new preprocessing function
    sections = preprocess_and_section(raw_text)

    # 3. Print the results to see what survived
    print("=== PROCESSED SECTIONS ===")
    print(json.dumps(sections, indent=4))

if __name__ == "__main__":
    main()