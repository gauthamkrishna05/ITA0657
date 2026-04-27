# Candidate Elimination Algorithm (Without CSV File)

def candidate_elimination(training_data):
    num_attributes = len(training_data[0]) - 1

    # Step 1: Initialize Specific Hypothesis (S)
    S = None
    for example in training_data:
        if example[-1] == "Yes":
            S = example[:-1].copy()
            break

    # If no positive examples found
    if S is None:
        print("No positive examples found. Version space is empty.")
        return None, None

    # Step 2: Initialize General Hypothesis (G)
    G = [['?' for _ in range(num_attributes)]]

    print("Initial Specific Boundary (S):", S)
    print("Initial General Boundary (G):", G)
    print("-" * 50)

    # Step 3: Process each training example
    for idx, example in enumerate(training_data, start=1):
        attributes = example[:-1]
        label = example[-1]

        print("Example", idx, ":", attributes, "->", label)

        # If Positive Example
        if label == "Yes":
            # Generalize S
            for i in range(num_attributes):
                if S[i] != attributes[i]:
                    S[i] = '?'

            # Remove inconsistent hypotheses from G
            G = [g for g in G if all(g[i] == '?' or g[i] == attributes[i] for i in range(num_attributes))]

        # If Negative Example
        elif label == "No":
            new_G = []

            for g in G:
                for i in range(num_attributes):
                    if g[i] == '?':
                        if S[i] != attributes[i]:
                            new_hypothesis = g.copy()
                            new_hypothesis[i] = S[i]
                            new_G.append(new_hypothesis)

            G = new_G

        print("Updated Specific Boundary (S):", S)
        print("Updated General Boundary (G):", G)
        print("-" * 50)

    return S, G


# Training dataset (directly given)
training_data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
]

# Run Candidate Elimination
S, G = candidate_elimination(training_data)

# Final Output
print("Final Specific Boundary (S):", S)
print("Final General Boundary (G):", G)
