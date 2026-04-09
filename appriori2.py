import pandas as pd
import numpy as np
from itertools import combinations
import matplotlib.pyplot as plt

# Chargement des données
df = pd.read_csv("heart_nominal.csv")

transactions = df.values.tolist()
transactions = [[str(item) for item in t] for t in transactions]
n = len(transactions)

print("Transactions:", n)

# Support
def get_support(itemset):
    return sum(1 for t in transactions if set(itemset).issubset(t)) / n

def compute_dynamic_thresholds():
    lengths = [len(t) for t in transactions]
    avg_len = np.mean(lengths)
    
    items = list(set(item for t in transactions for item in t))
    unique_items = len(items)

    # 1. Base 
    minsup_global = avg_len / unique_items

    
    supports = [get_support([item]) for item in items]
    std = np.std(supports)
    median = np.median(supports) 

    # 3. minsup dynamique (Moyenne globale + dispersion + médiane)
    minsup = minsup_global + (0.1 * std) + (0.2 * median)

    
    minsup = min(max(minsup, 0.05), 0.3)

    # minconf dynamique 
    minconf = 0.5 + 0.3 * std
    minconf = min(max(minconf, 0.5), 0.9)

    return minsup, minconf

# Apriori (générique)
def apriori(minsup):
    items = list(set(item for t in transactions for item in t))
    freq = []

    L = []
    for item in items:
        s = get_support([item])
        if s >= minsup:
            L.append((tuple([item]), s))
    freq.extend(L)

    k = 2
    while L:
        unique_items = set()
        for itemset, _ in L:
            unique_items.update(itemset)

        candidates = list(combinations(sorted(unique_items), k))

        L = []
        for c in candidates:
            s = get_support(c)
            if s >= minsup:
                L.append((c, s))

        freq.extend(L)
        k += 1

    return freq

# Génération des règles
def generate_rules(freq, minconf):
    rules = []

    for itemset, sup in freq:
        if len(itemset) < 2:
            continue

        for i in range(1, len(itemset)):
            for A in combinations(itemset, i):
                B = tuple(set(itemset) - set(A))

                supA = get_support(A)
                supB = get_support(B)

                if supA == 0 or supB == 0:
                    continue

                conf = sup / supA
                lift = conf / supB

                if conf >= minconf and lift > 1.1:
                    rules.append((A, B, sup, conf, lift))

    return rules


# Analyse des règles
def analyze_rules(rules):
    if len(rules) == 0:
        return 0, 0, 0

    avg_sup = np.mean([r[2] for r in rules])
    avg_conf = np.mean([r[3] for r in rules])
    avg_lift = np.mean([r[4] for r in rules])

    return avg_sup, avg_conf, avg_lift

# Execution
minsup_dyn, minconf_dyn = compute_dynamic_thresholds()

print("\nParamètres dynamiques:")
print("minsup =", round(minsup_dyn, 3))
print("minconf =", round(minconf_dyn, 3))

classic = apriori(0.2)
hybrid = apriori(minsup_dyn)

rules_classic = generate_rules(classic, 0.6)
rules_hybrid = generate_rules(hybrid, minconf_dyn)

# ========================
# Comparaison
# ========================
sup_c, conf_c, lift_c = analyze_rules(rules_classic)
sup_h, conf_h, lift_h = analyze_rules(rules_hybrid)

print("\n" + "="*60)
print(" COMPARAISON APRIORI")
print("="*60)

print(f"{'Métrique':<25} {'Classique':<15} {'ameliorer':<15}")
print("-"*60)

print(f"{'Patterns':<25} {len(classic):<15} {len(hybrid):<15}")
print(f"{'Règles':<25} {len(rules_classic):<15} {len(rules_hybrid):<15}")
print(f"{'Support moyen':<25} {sup_c:.3f}           {sup_h:.3f}")
print(f"{'Confiance moyenne':<25} {conf_c:.3f}           {conf_h:.3f}")
print(f"{'Lift moyen':<25} {lift_c:.3f}           {lift_h:.3f}")

print("="*60)

# ========================
# Visualisation
# ========================
labels = ["Patterns", "Règles"]

classic_values = [len(classic), len(rules_classic)]
hybrid_values = [len(hybrid), len(rules_hybrid)]

x = np.arange(len(labels))
width = 0.35

plt.figure()
plt.bar(x - width/2, classic_values, width, label="Classique")
plt.bar(x + width/2, hybrid_values, width, label="ameliorer")

plt.xticks(x, labels)
plt.title("Comparaison Apriori Classique vs ameliorer")
plt.legend()

plt.show()

# ========================
# Affichage des règles
# ========================
print("\n TOP RÈGLES ameliorerS (triées par lift)\n")

rules_hybrid = sorted(rules_hybrid, key=lambda x: x[4], reverse=True)

for A, B, sup, conf, lift in rules_hybrid[:10]:
    print(f"{A}  ==>  {B}")
    print(f"   support = {sup:.3f} | confiance = {conf:.3f} | lift = {lift:.3f}")
    print("-"*50)


import time

# ========================
#  Comparaison du Temps d'Exécution
# ========================
start_c = time.time()
freq_c = apriori(0.2)
rules_c = generate_rules(freq_c, 0.6)
end_c = time.time() - start_c

start_h = time.time()
freq_h = apriori(minsup_dyn)
rules_h = generate_rules(freq_h, minconf_dyn)
end_h = time.time() - start_h

# Nouveaux Graphiques
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# --- Graphique 1 : Temps d'exécution ---
ax1.bar(['Classique', 'ameliorer'], [end_c, end_h], color=['skyblue', 'salmon'])
ax1.set_title("Temps d'exécution (en secondes)")
ax1.set_ylabel("Secondes")

# --- Graphique 2 : Qualité des règles (Scatter Plot) ---
# On récupère support et confiance pour les deux méthodes
sup_classic = [r[2] for r in rules_classic]
conf_classic = [r[3] for r in rules_classic]
lift_classic = [r[4] for r in rules_classic]

sup_ameliorer = [r[2] for r in rules_hybrid]
conf_ameliorer = [r[3] for r in rules_hybrid]
lift_ameliorer = [r[4] for r in rules_hybrid]

ax2.scatter(sup_classic, conf_classic, alpha=0.5, label='Classique', c='blue')
ax2.scatter(sup_ameliorer, conf_ameliorer, alpha=0.8, label='ameliorer', c='red', marker='x', s=100)

ax2.set_xlabel("Support")
ax2.set_ylabel("Confiance")
ax2.set_title("Qualité des règles : Support vs Confiance")
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

print(f"\n Gain de temps : {((end_c - end_h) / end_c * 100):.1f}% plus rapide")