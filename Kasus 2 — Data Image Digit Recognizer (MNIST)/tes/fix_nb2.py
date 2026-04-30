import json

# Read notebook
with open(r'C:\KULIAH\SMST 8\deep learning\UTS\Kasus 2 — Data Image Digit Recognizer (MNIST)\mnist_solution.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Fix cell 2 - the data loading cell
cell = nb['cells'][2]  # Step 1 code cell
if cell['cell_type'] == 'code':
    # Replace with correct source
    cell['source'] = [
        "# Load data\n",
        'train_df = pd.read_csv("dataset/train.csv")\n',
        'test_df = pd.read_csv("dataset/test.csv")\n',
        "\n",
        'print(f"Training set shape: {train_df.shape}")\n',
        'print(f"Test set shape: {test_df.shape}")\n',
        "\n",
        "# Separate labels and features\n",
        'y = train_df["label"].values\n',
        'X = train_df.drop("label", axis=1).values\n',
        "X_test = test_df.values\n",
        "\n",
        'print(f"Training features shape: {X.shape}")\n',
        'print(f"Training labels shape: {y.shape}")\n',
        'print(f"Test features shape: {X_test.shape}")\n',
        "\n",
        "# Check class distribution\n",
        'print(f"Class distribution:")\n',
        "unique, counts = np.unique(y, return_counts=True)\n",
        "for digit, count in zip(unique, counts):\n",
        '    print(f"Digit {digit}: {count} samples")'
    ]
    print("Fixed cell 2 (Step 1)")

# Save back
with open(r'C:\KULIAH\SMST 8\deep learning\UTS\Kasus 2 — Data Image Digit Recognizer (MNIST)\mnist_solution.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print("Notebook fixed correctly!")
