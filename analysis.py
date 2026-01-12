# Import der benötigten Bibliotheken
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, shapiro, levene, f_oneway
from scipy.stats import mannwhitneyu, median_test
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# Stil-Einstellungen für schöne Grafiken
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('seaborn-whitegrid')
sns.set_palette("husl")


def dunn_test(data, val_col, group_col, alpha=0.05, method='bonferroni'):
    """
    Implementierung des Dunn-Tests für Post-hoc-Analysen nach Kruskal-Wallis
    """
    groups = data[group_col].unique()
    n_groups = len(groups)
    n_total = len(data)
    
    # Ränge berechnen
    data['ranks'] = data[val_col].rank()
    
    # Mittlere Ränge pro Gruppe
    mean_ranks = {}
    group_sizes = {}
    for group in groups:
        group_data = data[data[group_col] == group]
        mean_ranks[group] = group_data['ranks'].mean()
        group_sizes[group] = len(group_data)
    
    # Paarweise Vergleiche
    results = pd.DataFrame(index=groups, columns=groups)
    
    # Anzahl der Vergleiche für Bonferroni-Korrektur
    n_comparisons = n_groups * (n_groups - 1) / 2
    
    for g1, g2 in combinations(groups, 2):
        # Teststatistik berechnen
        diff = abs(mean_ranks[g1] - mean_ranks[g2])
        se = np.sqrt((n_total * (n_total + 1) / 12) * (1/group_sizes[g1] + 1/group_sizes[g2]))
        z = diff / se
        
        # P-Wert (zweiseitig)
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        
        # Bonferroni-Korrektur
        if method == 'bonferroni':
            p_value = min(p_value * n_comparisons, 1.0)
        
        results.loc[g1, g2] = p_value
        results.loc[g2, g1] = p_value
    
    # Diagonale auf 1 setzen
    for group in groups:
        results.loc[group, group] = 1.0
    
    return results.astype(float)

# ========================================
# DATEN EINLESEN UND VORBEREITEN
# ========================================

# Daten einlesen
url = "https://statistik.tu-dortmund.de/storages/statistik/r/Downloads/Studium/Studiengaenge-Infos/Data_Science/cycling.txt"
data = pd.read_csv(url, sep='\s+', quotechar='"')

print("Datenstruktur:")
print(data.info())
print("\nErste 5 Zeilen:")
print(data.head())

# Überprüfung auf fehlende Werte
print(f"\nAnzahl fehlender Werte: {data.isnull().sum().sum()}")

# Grundlegende Informationen
print(f"\nAnzahl Beobachtungen: {len(data)}")
print(f"Anzahl eindeutiger Fahrer: {data['all_riders'].nunique()}")
print(f"Anzahl Etappen: {data['stage'].nunique()}")
print(f"\nFahrerklassen: {data['rider_class'].unique()}")
print(f"Streckentypen: {data['stage_class'].unique()}")

# ========================================
# DESKRIPTIVE ANALYSE
# ========================================

print("\n" + "="*50)
print("DESKRIPTIVE STATISTIKEN")
print("="*50)

# 1. Zusammenfassende Statistiken nach Fahrerklasse
desc_rider = data.groupby('rider_class')['points'].agg([
    'count', 'mean', 'median', 'std', 'min', 'max',
    lambda x: x.quantile(0.25),
    lambda x: x.quantile(0.75)
]).round(2)
desc_rider.columns = ['n', 'Mittelwert', 'Median', 'SD', 'Min', 'Max', 'Q25', 'Q75']
desc_rider['IQR'] = desc_rider['Q75'] - desc_rider['Q25']
print("\nStatistiken nach Fahrerklasse:")
print(desc_rider)

# 2. Zusammenfassende Statistiken nach Streckentyp
desc_stage = data.groupby('stage_class')['points'].agg([
    'count', 'mean', 'median', 'std'
]).round(2)
desc_stage.columns = ['n', 'Mittelwert', 'Median', 'SD']
print("\nStatistiken nach Streckentyp:")
print(desc_stage)

# 3. Kreuztabelle: Fahrerklasse × Streckentyp
desc_interaction = data.groupby(['rider_class', 'stage_class'])['points'].agg([
    'count', 'mean', 'median', 'std'
]).round(2)
desc_interaction.columns = ['n', 'Mittelwert', 'Median', 'SD']
print("\nStatistiken nach Fahrerklasse und Streckentyp:")
print(desc_interaction)

# ========================================
# GRAFISCHE DARSTELLUNG
# ========================================

# KORREKTUR: Richtige Bezeichnung der Streckentypen!
stage_colors = {'flat': '#2E7D32', 'hills': '#FFA726', 'mount': '#C62828'}  # 'mount' statt 'mountain'!

# ===== ABBILDUNG 1: NUR BOXPLOTS =====
fig, ax = plt.subplots(figsize=(14, 7))

rider_order = ['All Rounder', 'Climber', 'Sprinter', 'Unclassed']

# Daten für gruppierte Boxplots vorbereiten
positions = []
data_to_plot = []
colors = []
labels = []
pos = 0

for rider in rider_order:
    for stage in ['flat', 'hills', 'mount']:  # 'mount' statt 'mountain'!
        subset = data[(data['rider_class'] == rider) & (data['stage_class'] == stage)]['points']
        if len(subset) > 0:
            data_to_plot.append(subset)
            positions.append(pos)
            colors.append(stage_colors[stage])
            if pos % 3 == 0:
                labels.append(rider)
        pos += 1
    pos += 1  # Abstand zwischen Fahrerklassen

bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6, patch_artist=True,
                showfliers=True, flierprops=dict(marker='o', markersize=3, alpha=0.3))

# Farben setzen
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# X-Achsen-Labels
ax.set_xticks([1.0, 5.0, 9.0, 13.0])
ax.set_xticklabels(rider_order, rotation=45, ha='right')
ax.set_ylabel('Punkte', fontsize=11)
ax.set_xlabel('Fahrerklasse', fontsize=11)
ax.set_title('Verteilung der Punkte nach Fahrerklasse und Streckentyp', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# Legende erstellen
from matplotlib.patches import Rectangle
legend_elements = [Rectangle((0,0),1,1, facecolor=stage_colors['flat'], alpha=0.7, label='Flachetappe'),
                   Rectangle((0,0),1,1, facecolor=stage_colors['hills'], alpha=0.7, label='Hügeletappe'),
                   Rectangle((0,0),1,1, facecolor=stage_colors['mount'], alpha=0.7, label='Bergetappe')]
ax.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.savefig('abbildung1_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

# ===== ABBILDUNG 2: NUR VIOLINPLOTS =====
fig, ax = plt.subplots(figsize=(10, 7))

parts = ax.violinplot([data[data['rider_class'] == rc]['points'].values 
                        for rc in rider_order],
                       positions=range(len(rider_order)),
                       showmedians=True, showextrema=True)

# Violinplots einfärben
for pc, color in zip(parts['bodies'], sns.color_palette("husl", 4)):
    pc.set_facecolor(color)
    pc.set_alpha(0.6)

ax.set_xticks(range(len(rider_order)))
ax.set_xticklabels(rider_order, rotation=45, ha='right')
ax.set_ylabel('Punkte', fontsize=11)
ax.set_xlabel('Fahrerklasse', fontsize=11)
ax.set_title('Verteilungsdichte der Punkte nach Fahrerklasse', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('abbildung2_violinplot.png', dpi=300, bbox_inches='tight')
plt.show()

# ===== ABBILDUNG 3: INTERAKTIONSPLOT =====
fig, ax = plt.subplots(figsize=(10, 6))

# Mittelwerte für Interaktionsplot berechnen
interaction_means = data.groupby(['rider_class', 'stage_class'])['points'].mean().unstack()

# Linienplot mit sicherer Indexierung
for stage in ['flat', 'hills', 'mount']:  # 'mount' statt 'mountain'!
    if stage in interaction_means.columns:
        available_riders = [r for r in rider_order if r in interaction_means.index]
        stage_labels = {'flat': 'Flachetappe', 'hills': 'Hügeletappe', 'mount': 'Bergetappe'}
        ax.plot(available_riders, 
               interaction_means.loc[available_riders, stage], 
               marker='o', markersize=8, linewidth=2, 
               label=stage_labels[stage], 
               color=stage_colors[stage])

ax.set_xlabel('Fahrerklasse', fontsize=11)
ax.set_ylabel('Mittlere Punkte', fontsize=11)
ax.set_title('Interaktion zwischen Fahrerklasse und Streckentyp', fontsize=12, fontweight='bold')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('abbildung3_interaktion.png', dpi=300, bbox_inches='tight')
plt.show()

# ========================================
# HYPOTHESENTESTS
# ========================================

print("\n" + "="*50)
print("HYPOTHESENTESTS")
print("="*50)

# TEST 1: Unterschiede zwischen Fahrerklassen
print("\n### TEST 1: Unterschiede zwischen Fahrerklassen ###")
print("H0: Alle Fahrerklassen haben die gleiche Verteilung der Punktzahlen")

# Normalitätstests für jede Gruppe
print("\nNormalitätstests (Shapiro-Wilk):")
normality_results = []
for rider_class in data['rider_class'].unique():
    subset = data[data['rider_class'] == rider_class]['points']
    # Shapiro-Test kann maximal 5000 Werte verarbeiten
    if len(subset) > 5000:
        subset_sample = subset.sample(n=5000, random_state=42)
    else:
        subset_sample = subset
    stat, p = shapiro(subset_sample)
    normality_results.append({
        'Fahrerklasse': rider_class,
        'W-Statistik': round(stat, 4),
        'p-Wert': round(p, 4),
        'Normal': 'Ja' if p > 0.05 else 'Nein'
    })
    print(f"{rider_class}: W={stat:.4f}, p={p:.4f}")

# Levene-Test für Varianzhomogenität
print("\nLevene-Test für Varianzhomogenität:")
groups = [data[data['rider_class'] == rc]['points'].values 
          for rc in data['rider_class'].unique()]
stat_levene, p_levene = levene(*groups)
print(f"F-Statistik: {stat_levene:.4f}, p-Wert: {p_levene:.4f}")
print(f"Varianzen sind {'homogen' if p_levene > 0.05 else 'heterogen'}")

# Kruskal-Wallis-Test (nicht-parametrisch)
print("\nKruskal-Wallis-Test:")
stat_kruskal, p_kruskal = kruskal(*groups)
print(f"H-Statistik: {stat_kruskal:.4f}")
print(f"p-Wert: {p_kruskal:.6f}")
print(f"Freiheitsgrade: {len(groups) - 1}")

# Effektstärke Epsilon-Quadrat
n = len(data)
k = len(groups)
# Korrigierte Formel für Epsilon-Quadrat
epsilon_squared = (stat_kruskal - k + 1) / (n - k)
print(f"Effektstärke (Epsilon²): {epsilon_squared:.4f}")

# Interpretation der Effektstärke
if epsilon_squared < 0.01:
    effect_interpretation = "vernachlässigbar"
elif epsilon_squared < 0.06:
    effect_interpretation = "klein"
elif epsilon_squared < 0.14:
    effect_interpretation = "mittel"
else:
    effect_interpretation = "groß"
print(f"Interpretation: {effect_interpretation}er Effekt")

if p_kruskal < 0.05:
    print("\n=> Die Nullhypothese wird verworfen (α = 0.05)")
    print("=> Es gibt signifikante Unterschiede zwischen den Fahrerklassen")
    
    # Post-hoc-Test: Dunn-Test mit Bonferroni-Korrektur
    print("\n### Post-hoc-Analyse: Dunn-Test mit Bonferroni-Korrektur ###")
    
    # Verwende eigene Implementierung
    dunn_results = dunn_test(data.copy(), val_col='points', group_col='rider_class', 
                             method='bonferroni')
    print("\nP-Werte der paarweisen Vergleiche:")
    print(dunn_results.round(4))
    
    # Signifikante Unterschiede markieren
    print("\nSignifikante Unterschiede (p < 0.05):")
    for i in range(len(dunn_results)):
        for j in range(i+1, len(dunn_results)):
            p_val = dunn_results.iloc[i, j]
            if p_val < 0.05:
                print(f"{dunn_results.index[i]} vs {dunn_results.columns[j]}: p = {p_val:.4f}")

# TEST 2: Interaktion zwischen Fahrerklasse und Streckentyp
print("\n### TEST 2: Zweifaktorielle ANOVA ###")
print("Untersuchung der Haupteffekte und Interaktion")

# ANOVA-Modell
model = ols('points ~ C(rider_class) * C(stage_class)', data=data).fit()
anova_table = anova_lm(model, typ=2)
print("\nANOVA-Tabelle:")
print(anova_table.round(4))

# Effektstärken (Eta-Quadrat)
print("\nEffektstärken (η²):")
for idx in anova_table.index[:-1]:  # Ohne Residuen
    eta_squared = anova_table.loc[idx, 'sum_sq'] / anova_table['sum_sq'].sum()
    print(f"{idx}: η² = {eta_squared:.4f}")

# Zusätzliche robuste Tests
print("\n### Zusätzliche robuste Verfahren ###")

# Mood's Median Test
print("\nMood's Median-Test:")
stat_mood, p_mood, med, cont_table = median_test(*groups)
print(f"Chi²-Statistik: {stat_mood:.4f}")
print(f"p-Wert: {p_mood:.6f}")
print(f"Gesamtmedian: {med:.2f}")

# ERGEBNISTABELLEN

print("\n" + "="*50)
print("TABELLEN FÜR DEN BERICHT")
print("="*50)

# Tabelle 1: Deskriptive Statistiken nach Fahrerklasse
print("\n### Tabelle 1: Deskriptive Statistiken ###")
print(desc_rider)

# Tabelle 2: Kreuztabelle für LaTeX
print("\n### Tabelle 2: Mittelwerte nach Fahrerklasse und Streckentyp ###")
interaction_pivot = data.pivot_table(values='points', 
                                     index='rider_class', 
                                     columns='stage_class', 
                                     aggfunc='mean')
print(interaction_pivot.round(2))

# Speichern der wichtigsten Ergebnisse
results_summary = {
    'n_total': len(data),
    'n_riders': data['all_riders'].nunique(),
    'n_stages': data['stage'].nunique(),
    'kruskal_h': round(stat_kruskal, 4),
    'kruskal_p': round(p_kruskal, 6),
    'epsilon_squared': round(epsilon_squared, 4),
    'effect_size': effect_interpretation,
    'levene_f': round(stat_levene, 4),
    'levene_p': round(p_levene, 4)
}

print("\n### Zusammenfassung der Hauptergebnisse ###")
for key, value in results_summary.items():
    print(f"{key}: {value}")

# Detaillierte Gruppenstatistiken für den Bericht
print("\n### Detaillierte Gruppenstatistiken für LaTeX ###")
for rider in rider_order:
    subset = data[data['rider_class'] == rider]['points']
    print(f"\n{rider}:")
    print(f"  n = {len(subset)}")
    print(f"  Mittelwert = {subset.mean():.2f}")
    print(f"  Median = {subset.median():.2f}")
    print(f"  SD = {subset.std():.2f}")
    print(f"  Min = {subset.min():.0f}")
    print(f"  Max = {subset.max():.0f}")
    print(f"  Q25 = {subset.quantile(0.25):.2f}")
    print(f"  Q75 = {subset.quantile(0.75):.2f}")
    print(f"  IQR = {subset.quantile(0.75) - subset.quantile(0.25):.2f}")

# ANOVA-Details für LaTeX
print("\n### ANOVA-Details für LaTeX ###")
for idx in anova_table.index:
    print(f"\n{idx}:")
    print(f"  SS = {anova_table.loc[idx, 'sum_sq']:.2f}")
    print(f"  df = {anova_table.loc[idx, 'df']:.0f}")
    if idx != 'Residual':
        print(f"  MS = {anova_table.loc[idx, 'mean_sq']:.2f}")
        print(f"  F = {anova_table.loc[idx, 'F']:.4f}")
        print(f"  p = {anova_table.loc[idx, 'PR(>F)']:.6f}")

# Normalitätstests als Tabelle
normality_df = pd.DataFrame(normality_results)
print("\n### Normalitätstests Tabelle ###")
print(normality_df)

# Anzahl der Fahrer pro Klasse
print("\n### Anzahl verschiedener Fahrer pro Klasse ###")
for rider_class in rider_order:
    n_unique = data[data['rider_class'] == rider_class]['all_riders'].nunique()
    print(f"{rider_class}: {n_unique} verschiedene Fahrer")



