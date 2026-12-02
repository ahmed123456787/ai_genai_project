# Recherche d'information neuronale sur SciFact : dense retrieval → re-ranking → SALTR → RAG

TP du module *Advanced and Intelligent Information Retrieval* (chapitre 6 : NLP for IR et Machine learning for IR).

Pour une **affirmation scientifique** (claim), le système trouve les résumés d'articles qui la **soutiennent ou la réfutent**, les classe, puis génère une réponse **citée** avec un verdict.

```
claim ─┬─ BM25 ───────────────────────────────┐
       ├─ 5 bi-encodeurs + HNSW (ensemble) ───┤ RRF → pool top-50 ─┬─ cross-encodeurs (MS MARCO, bge-reranker-v2-m3, bge-reranker fine-tuné)
       └─ bi-encodeur fine-tuné + HNSW ───────┘                    ├─ NLI : P(soutient), P(réfute), P(neutre)
                                                                   └─▶ SALTR (LambdaMART) → top-k ordonné → RAG LangChain + Groq
                                                                                                         (verdict, citations, abstention)
```

## Contenu

| Fichier | Rôle |
|---|---|
| `TP_RI_SciFact.ipynb` | Le TP complet, à exécuter de haut en bas dans Colab (GPU T4) |
| `common.py` | Tokenisation, RRF (2 runs pondérés / N runs), queue de re-ranking, nDCG, modèle d'α adaptatif |
| `evaluate.py` | Les métriques du cours avec `ranx` (+ auto-test : `python evaluate.py`) |
| `data/s2_meta.json` | Année, revue, auteurs, lien de 4 736 articles du corpus (Semantic Scholar, titres vérifiés) |

## Lancer

1. Ouvrir `TP_RI_SciFact.ipynb` dans Colab → *Exécution → Modifier le type d'exécution → GPU T4*.
2. (Optionnel, pour le RAG) ajouter la clé gratuite de [console.groq.com](https://console.groq.com) dans les *Secrets* Colab sous le nom `GROQ_API_KEY`.
3. *Exécution → Tout exécuter* (≈ 45–60 min). La première cellule clone ce dépôt pour récupérer `common.py`, `evaluate.py` et `data/`.
4. L'interface Gradio s'ouvre à la cellule [20] (lien public `*.gradio.live`).

Test rapide sans GPU : mettre `SMOKE = True` dans la cellule [1] (petits modèles, 80 requêtes train / 40 test, ≈ 15 min sur CPU). Les chiffres n'ont alors aucune valeur : c'est seulement une vérification que tout s'exécute.

## Protocole

- **Données :** SciFact (BEIR), 5 183 résumés, 809 claims d'entraînement, **300 claims de test**, ≈ 1,13 document pertinent par claim.
- **Métriques :** Recall@5/10/50, Precision@5/10, MRR@10, MAP, **nDCG@10** (principale). Comme il y a ≈ 1,13 document pertinent par claim, P@10 ne peut pas dépasser ≈ 0,113 : le notebook affiche ce plafond.
- **Aucune fuite du test :** le modèle dense, α, la variante finale et les hyperparamètres sont tous choisis sur le train (validation croisée 5 folds). Les modèles fine-tunés sont entraînés en **cross-fitting** (deux moitiés du train + un modèle complet), donc les scores des requêtes train qui servent à entraîner le learning-to-rank viennent de modèles qui ne les ont jamais vues.
- **Significativité :** t-test apparié (`ranx.compare`) sur les 300 claims du test.

## Étapes

1. **BM25** : baseline lexicale.
2. **Bi-encodeurs** all-MiniLM-L6-v2, all-mpnet-base-v2, e5-base-v2, bge-base-en-v1.5, gte-base, chacun avec ses préfixes. Index **HNSW** (`hnswlib`, M=16, ef=200), comparé à la recherche exacte (rappel@10 de l'ANN, latence, taille de l'index).
3. **Hybride** BM25 + dense : RRF, α fixe optimisé, α adaptatif par requête (baseline).
4. **Fine-tuning du bi-encodeur** : MultipleNegativesRankingLoss avec négatifs difficiles.
5. **Re-ranking** du top-50 : `ms-marco-MiniLM-L-6-v2`, `bge-reranker-v2-m3` (zero-shot) et `bge-reranker-base` **fine-tuné** (BCE, négatifs difficiles).
6. **Contribution : SALTR** (voir plus bas).
7. **RAG** LangChain : retriever LangChain maison qui appelle tout le pipeline, LLM Groq (Llama 3.3 70B), verdict SUPPORTED / REFUTED / MIXED / INSUFFICIENT, citations [n], **abstention calibrée** (répondre / avec réserve / s'abstenir) validée par une expérience contrefactuelle, **LLM-as-a-judge**.
8. **Interface Gradio** : liste ordonnée des documents (top-20 par défaut) avec titre, année, revue, auteurs, lien, score, badge SOUTIENT / RÉFUTE et ✔ si le document est pertinent dans les qrels. À côté : la réponse RAG. Un onglet « Évaluation » affiche toutes les métriques.

## Contribution : SALTR (*Stance-Aware Learning-To-Rank*)

**Constat.** Dans SciFact, un document est pertinent s'il apporte une preuve **pour ou contre** la claim. Les re-rankers sont entraînés sur MS MARCO à reconnaître une **proximité de sujet**. Un résumé qui **contredit** la claim (« X n'augmente *pas* Y ») est pourtant une preuve, et ces modèles ne le valorisent pas explicitement.

**Méthode.**
1. Un modèle NLI (`nli-deberta-v3-base` ; prémisse = résumé, hypothèse = claim) mesure la **position** de chaque candidat : P(soutient), P(réfute) et le *caractère probant* 1 − P(neutre).
2. Un **LambdaMART** (`LightGBM`, objectif `lambdarank`, approche listwise du cours, qui optimise directement nDCG) fusionne ces signaux avec tous les autres : BM25, 5 bi-encodeurs, bi-encodeur fine-tuné, 3 cross-encodeurs et rang dans le pool. Chaque signal est donné en valeur brute **et** en écart au meilleur candidat de la même requête.
3. **Ablation :** on ajoute les familles de signaux une à une (lexical + dense → + fine-tuné → + cross-encodeurs → **+ position NLI**). On compare aussi une approche pointwise (régression logistique) et une fusion non supervisée (RRF des re-rankers).
4. **Analyse :** pour les documents pertinents du test, on compare leur rang moyen avant et après l'ajout de la position NLI, selon qu'ils *soutiennent* ou *réfutent* la claim (`stance_analysis.csv`).

La position NLI sert aussi en génération. Elle est donnée au LLM comme indice et affichée dans l'interface, et le RAG produit un **verdict** au lieu d'un simple résumé.

## Résultats

Après exécution, le notebook écrit `results_tables.md`, `results_metrics.csv`, `stance_analysis.csv`, `figures/ndcg10_systems.png` et `figures/feature_importance.png` : ce sont les tableaux et figures du rapport.

## Limites

- Les qrels de SciFact sont incomplets : un document « non pertinent » peut en réalité être une preuve. Cela pénalise P@k et rend l'expérience contrefactuelle d'abstention approximative.
- Le NLI est calculé sur le résumé entier, alors que ces modèles sont entraînés sur des phrases. Un NLI au niveau de la phrase (max sur les phrases) serait plus précis mais ≈ 10× plus coûteux.
- Le LLM-as-a-judge est une évaluation complémentaire, pas une vérité terrain.
