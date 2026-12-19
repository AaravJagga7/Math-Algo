"""Type in a patient's measurements and get the model's answer.   python3 -m backend.predict"""
from backend.model import CAN_BE_MISSING, FEATURES, LIMITS, load

PROMPTS = ["Pregnancies", "Glucose (mg/dL)", "Blood pressure, diastolic (mm Hg)", "Skin thickness (mm)",
           "Insulin (µU/mL)", "BMI (kg/m²)", "Pedigree, family-history score (0.08 to 2.42 in the data)", "Age (years)"]


def ask(j):
    """Keep asking until the value is usable. 0 stands for "not measured"."""
    lo, hi = LIMITS[FEATURES[j]]
    optional = j in CAN_BE_MISSING
    while True:
        text = input(f"{PROMPTS[j]}{' [Enter = not measured]' if optional else ''}: ").strip()
        if not text and optional:
            return 0.0
        try:
            v = float(text)
        except ValueError:
            print("  Please type a number.")
            continue
        if lo <= v <= hi and (j != 0 or v == int(v)):
            return v
        print(f"  Please type a {'whole ' if j == 0 else ''}number from {lo} to {hi}.")


def main():
    model, record = load()
    row = [ask(j) for j in range(len(FEATURES))]
    p, cut = model.predict_proba([row])[0], record["threshold"]
    print(f"\nEstimated probability of diabetes: {p:.1%}")
    print(f"{'Higher' if p >= cut else 'Lower'} risk (the cut-off is {cut:.1%})")
    missing = [FEATURES[j].replace("_", " ") for j in CAN_BE_MISSING if row[j] == 0]
    if missing:
        print("Not measured, so the training median was used:", ", ".join(missing))
    print("What pushed the score (+ raises it, - lowers it):")
    parts = model.contributions([row])[0]
    for j in sorted(range(len(FEATURES)), key=lambda j: -abs(parts[j])):
        print(f"  {FEATURES[j].replace('_', ' '):15s}{parts[j]:+.2f}")
    print("A classroom model, not medical advice.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
