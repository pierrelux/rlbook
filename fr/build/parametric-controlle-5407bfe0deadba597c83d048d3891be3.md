---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---
# Correcteurs paramétriques et approchés

La commande prédictive en temps réel impose des limites strictes au calcul. Dans des applications comme l'optique adaptative, le correcteur doit fonctionner à des cadences de l'ordre du kilohertz. Une fréquence d'échantillonnage de 1000 Hz ne laisse qu'une milliseconde par pas pour calculer et appliquer une entrée de commande. L'efficacité devient donc une préoccupation de premier plan.

La structure de la commande prédictive se prête naturellement à la réutilisation de l'optimisation. Chaque pas de temps exige la résolution d'un problème ayant la même dynamique et les mêmes contraintes. Seuls l'état initial, les prévisions ou les signaux de référence changent. Plutôt que de traiter chaque instance comme un nouveau problème, on peut formuler la commande prédictive comme un *problème d'optimisation paramétrique* et s'intéresser à la façon dont la solution évolue avec le paramètre.

La solution précédente, sa sensibilité locale ou une approximation apprise
peuvent-elles remplacer une partie de l'optimisation en ligne suivante sans
masquer le moment où cette approximation cesse d'être valide?

## Cadre général : l'optimisation paramétrique

Comment l'optimum et la valeur optimale changent-ils lorsque le paramètre
d'état initial, de prévision ou de référence se déplace?

On part d'un problème d'optimisation général indexé par un paramètre $\boldsymbol{\theta} \in \Theta \subset \mathbb{R}^p$ :

$$
\begin{aligned}
\min_{\mathbf{x} \in \mathbb{R}^n} \quad & f(\mathbf{x}; \boldsymbol{\theta}) \\
\text{s.c.} \quad & \mathbf{g}(\mathbf{x}; \boldsymbol{\theta}) \le \mathbf{0}, \\
& \mathbf{h}(\mathbf{x}; \boldsymbol{\theta}) = \mathbf{0}.
\end{aligned}
$$

Pour chaque valeur de $\boldsymbol{\theta}$, on obtient un problème d'optimisation concret. Le but est de comprendre comment l'optimum $\mathbf{x}^\star(\boldsymbol{\theta})$ et la fonction de valeur

$$
v(\boldsymbol{\theta}) := \inf\{\, f(\mathbf{x}; \boldsymbol{\theta}) : \mathbf{x} \text{ réalisable en } \boldsymbol{\theta}\,\}
$$

dépendent de $\boldsymbol{\theta}$.

Lorsque le problème est lisse et régulier, les conditions de Karush-Kuhn-Tucker (KKT) caractérisent l'optimalité :

$$
\begin{aligned}
\nabla_{\mathbf{x}} f(\mathbf{x}; \boldsymbol{\theta})
+ \nabla_{\mathbf{x}} \mathbf{g}(\mathbf{x}; \boldsymbol{\theta})^\top \boldsymbol{\lambda}
+ \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}; \boldsymbol{\theta})^\top \boldsymbol{\nu} &= 0, \\
\mathbf{g}(\mathbf{x}; \boldsymbol{\theta}) \le 0, \quad
\boldsymbol{\lambda} \ge 0, \quad
\lambda_i g_i(\mathbf{x}; \boldsymbol{\theta}) &= 0, \\
\mathbf{h}(\mathbf{x}; \boldsymbol{\theta}) &= 0.
\end{aligned}
$$

Si l'ensemble actif reste fixe lorsque $\boldsymbol{\theta}$ varie, le théorème des fonctions implicites garantit que les applications

$$
\boldsymbol{\theta} \mapsto \mathbf{x}^\star(\boldsymbol{\theta}), \quad
\boldsymbol{\theta} \mapsto \boldsymbol{\lambda}^\star(\boldsymbol{\theta}), \quad
\boldsymbol{\theta} \mapsto \boldsymbol{\nu}^\star(\boldsymbol{\theta})
$$

sont différentiables.

En programmation linéaire et quadratique, cette structure devient encore plus facile à exploiter. Considérons un programme linéaire qui dépend de façon affine de $\boldsymbol{\theta}$ :

$$
\min_{\mathbf{x}} \ \mathbf{c}(\boldsymbol{\theta})^\top \mathbf{x}
\quad \text{s.c.} \quad \mathbf{A}(\boldsymbol{\theta})\mathbf{x} \le \mathbf{b}(\boldsymbol{\theta}).
$$

Chaque ensemble actif détermine une base, et donc une région de $\Theta$ dans laquelle la solution est affine en $\boldsymbol{\theta}$. L'espace des paramètres réalisables est partitionné en régions polyédrales, chacune munie de sa propre loi affine.

De même, dans les programmes quadratiques strictement convexes

$$
\min_{\mathbf{x}} \ \tfrac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x} + \mathbf{q}(\boldsymbol{\theta})^\top \mathbf{x}
\quad \text{s.c.} \quad \mathbf{A}\mathbf{x} \le \mathbf{b}(\boldsymbol{\theta}), \qquad \mathbf{H} \succ 0,
$$

chaque ensemble actif conduit encore à un optimum affine, avec une structure globale affine par morceaux et une fonction de valeur quadratique par morceaux.

La programmation paramétrique s'intéresse à la structure de l'application $\boldsymbol{\theta} \mapsto \mathbf{x}^\star(\boldsymbol{\theta})$ et aux régions sur lesquelles cette application prend une forme simple.

### Sensibilité de la solution par le théorème des fonctions implicites

On rencontre souvent des équations de la forme

$$
F(y,\boldsymbol{\theta})=0,
$$

où $y\in\mathbb{R}^m$ sont les inconnues et $\boldsymbol{\theta}\in\mathbb{R}^p$ les paramètres. Le **théorème des fonctions implicites** affirme que, si $F$ est lisse et que la jacobienne par rapport à $y$,

$$
\frac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star),
$$

est inversible en une solution $(y^\star,\boldsymbol{\theta}^\star)$, alors il existe, dans un voisinage de $\boldsymbol{\theta}^\star$, une unique application lisse $y(\boldsymbol{\theta})$ telle que $F(y(\boldsymbol{\theta}),\boldsymbol{\theta})=0$ et $y(\boldsymbol{\theta}^\star)=y^\star$. De plus, sa dérivée est

$$
\frac{d y}{d\boldsymbol{\theta}}(\boldsymbol{\theta}^\star)
\;=\;
-\Big(\tfrac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star)\Big)^{-1}
\;\tfrac{\partial F}{\partial \boldsymbol{\theta}}(y^\star,\boldsymbol{\theta}^\star).
$$

Autrement dit : si la jacobienne carrée en $y$ est non singulière, la solution varie de façon lisse avec le paramètre, et on peut la dériver en résolvant un seul système linéaire.

Revenons à $(P_{\theta})$ et à son système KKT. Regroupons les variables primales et duales en

$$
y \;:=\; (\mathbf{x},\,\boldsymbol{\lambda},\,\boldsymbol{\nu}),
$$

et écrivons les équations KKT comme un seul résidu

$$
F(y,\boldsymbol{\theta}) \;=\; 
\begin{bmatrix}
\nabla_{\mathbf{x}} f(\mathbf{x};\boldsymbol{\theta})
+ \nabla_{\mathbf{x}} \mathbf{g}(\mathbf{x};\boldsymbol{\theta})^\top \boldsymbol{\lambda}
+ \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x};\boldsymbol{\theta})^\top \boldsymbol{\nu} \\
\mathbf{h}(\mathbf{x};\boldsymbol{\theta}) \\
\mathbf{g}_\mathcal{A}(\mathbf{x};\boldsymbol{\theta})
\end{bmatrix}
\;=\; \mathbf{0}.
$$

Ici, $\mathcal{A}$ désigne l'ensemble des contraintes d'inégalité actives à la solution (la partie de complémentarité est encodée en gardant $\mathcal{A}$ fixe; voir plus bas).

Pour invoquer le théorème des fonctions implicites, il faut que la jacobienne $\partial F/\partial y$ soit inversible en $(y^\star,\boldsymbol{\theta}^\star)$. Les conditions de régularité habituelles qui l'assurent sont :

* **LICQ (qualification des contraintes par indépendance linéaire)** en $(\mathbf{x}^\star,\boldsymbol{\theta}^\star)$ : les gradients de toutes les contraintes actives sont linéairement indépendants.
* **Condition suffisante du second ordre** sur le cône critique (le hessien du lagrangien est défini positif sur les directions réalisables).
* **Complémentarité stricte** (facultative mais commode) : chaque inégalité active a un multiplicateur strictement positif.

Sous ces conditions, la **matrice KKT**,

$$
K \;=\;
\frac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star)
\;=\;
\begin{bmatrix}
\nabla^2_{\mathbf{x}\mathbf{x}} \mathcal{L}(\mathbf{x}^\star,\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star;\boldsymbol{\theta}^\star)
& \nabla_{\mathbf{x}} \mathbf{g}_\mathcal{A}(\mathbf{x}^\star;\boldsymbol{\theta}^\star)^\top
& \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}^\star;\boldsymbol{\theta}^\star)^\top \\
\nabla_{\mathbf{x}} \mathbf{g}_\mathcal{A}(\mathbf{x}^\star;\boldsymbol{\theta}^\star) & 0 & 0 \\
\nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}^\star;\boldsymbol{\theta}^\star) & 0 & 0
\end{bmatrix},
$$

est non singulière. Ici, $\mathcal{L}=f+\boldsymbol{\lambda}^\top \mathbf{g}+\boldsymbol{\nu}^\top \mathbf{h}$.

La sensibilité du membre de droite aux paramètres est

$$
G \;=\; \frac{\partial F}{\partial \boldsymbol{\theta}}(y^\star,\boldsymbol{\theta}^\star)
\;=\;
\begin{bmatrix}
\nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} f
+ \sum_{i\in\mathcal{A}} \lambda_i^\star \nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} g_i
+ \sum_j \nu_j^\star \nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} h_j \\
\nabla_{\boldsymbol{\theta}} \mathbf{h} \\
\nabla_{\boldsymbol{\theta}} \mathbf{g}_\mathcal{A}
\end{bmatrix}_{(\mathbf{x}^\star,\boldsymbol{\theta}^\star)} .
$$

Le théorème des fonctions implicites donne alors la **différentiabilité locale de l'optimum et des multiplicateurs** :

$$
\frac{d y^\star}{d\boldsymbol{\theta}}(\boldsymbol{\theta}^\star)
\;=\; -\,K^{-1} G.
$$

La formule ci-dessus est valide **tant que l'ensemble actif $\mathcal{A}$ ne change pas**. Si une contrainte passe d'active à inactive ou l'inverse, l'application reste lisse par morceaux, mais la dérivée peut sauter. En commande prédictive, c'est précisément pourquoi les démarrages à chaud sont très efficaces la plupart du temps et exigent à l'occasion une nouvelle factorisation lorsque l'ensemble actif bascule.

En commande prédictive paramétrique, $\boldsymbol{\theta}$ regroupe l'état courant, les références et les prévisions. Le théorème des fonctions implicites nous dit que, sous des hypothèses de régularité et avec un ensemble actif stable, la trajectoire optimale et la première entrée varient de façon lisse avec $\boldsymbol{\theta}$. L'application linéaire $-K^{-1}G$ est exactement l'objet utilisé dans les démarrages à chaud fondés sur la sensibilité et dans les itérations en temps réel : de petites variations de $\boldsymbol{\theta}$ peuvent être propagées au moyen d'une seule résolution KKT pour mettre à jour l'estimation primale-duale avant d'effectuer un ou deux pas de Newton ou de PQS.

### Commande prédictive par prédiction-correction

On part d'un problème lisse de recherche de racine

$$
F(y)=0,\qquad F:\mathbb{R}^m\to\mathbb{R}^m.
$$

La **méthode de Newton** itère

$$
y^{(t+1)} \;=\; y^{(t)} - \big[\nabla F(y^{(t)})\big]^{-1} F\big(y^{(t)}\big),
$$

ou, de façon équivalente, résout le système linéarisé

$$
\nabla F(y^{(t)})\,\Delta y^{(t)} = -F\big(y^{(t)}\big),\qquad y^{(t+1)}=y^{(t)}+\Delta y^{(t)}.
$$

La convergence est locale et rapide lorsque la jacobienne est non singulière et que l'estimation initiale est proche.

Supposons maintenant que la racine dépende d'un paramètre :

$$
F\big(y,\theta\big)=0,\qquad \theta\in\mathbb{R}.
$$

On veut le chemin des solutions $\theta\mapsto y^\star(\theta)$. La **continuation numérique** fait avancer $\theta$ par petits pas et utilise la solution précédente comme démarrage à chaud pour la résolution de Newton suivante. C'est la façon la plus simple et la plus efficace de « suivre » les solutions de systèmes paramétriques.

En une solution connue $(y^\star,\theta^\star)$, on dérive $F(y^\star(\theta),\theta)=0$ par rapport à $\theta$ :

$$
\nabla_y F(y^\star,\theta^\star)\,\frac{dy^\star}{d\theta}(\theta^\star) \;+\; \nabla_\theta F(y^\star,\theta^\star) \;=\; 0.
$$

Si $\nabla_y F$ est inversible (conditions du théorème des fonctions implicites), la **tangente** est

$$
\frac{dy^\star}{d\theta}(\theta^\star) \;=\; -\big[\nabla_y F(y^\star,\theta^\star)\big]^{-1}\,\nabla_\theta F(y^\star,\theta^\star).
$$

C'est exactement la formule de **dérivation implicite**. La continuation l'utilise comme **prédicteur** :

$$
y_{\text{préd}} \;=\; y^\star(\theta^\star) \;+\; \Delta\theta\;\frac{dy^\star}{d\theta}(\theta^\star).
$$

Quelques pas **correcteurs** appliquent ensuite la méthode de Newton à $F(\,\cdot\,,\theta^\star+\Delta\theta)=0$ à partir de $y_{\text{préd}}$. Si la méthode de Newton converge rapidement, le pas $\Delta\theta$ était approprié; sinon, on réduit $\Delta\theta$ et on recommence.

Pour les systèmes KKT paramétriques, on pose $y=(\mathbf{x},\boldsymbol{\lambda},\boldsymbol{\nu})$, où $\mathbf{x}$ empile les variables de décision primales (états et entrées), et $F(y,\theta)=0$ le résidu KKT, où $\theta$ regroupe l'état, les références et les prévisions. La **matrice KKT** $K=\partial F/\partial y$ et la **sensibilité aux paramètres** $G=\partial F/\partial \theta$ donnent la tangente

$$
\frac{dy^\star}{d\theta} \;=\; -\,K^{-1}G.
$$

La continuation devient alors :

1. **Prédicteur** : $y_{\text{préd}} = y^\star + (\Delta\theta)\,(-K^{-1}G)$.
2. **Correcteur** : quelques pas de Newton ou de PQS sur les équations KKT au nouveau $\theta$.

En commande prédictive, on obtient ainsi des **démarrages à chaud** efficaces d'un instant à l'autre. Lorsque le paramètre $\theta_t$ (état courant et références) change légèrement, on prédit le nouveau point primal-dual et on le corrige en 1 ou 2 itérations, ce qui suffit souvent à atteindre la tolérance en temps réel.



## Optimisation amortie et approximation neuronale des correcteurs

Une fonction entraînée peut-elle approcher l'optimiseur paramétrique d'assez
près pour remplacer la plupart des résolutions en ligne?

L'idée de réutiliser la structure entre des problèmes d'optimisation semblables n'est pas propre à la programmation paramétrique. En apprentissage automatique, un concept apparenté, l'**optimisation amortie**, vise à réduire le coût d'inférences répétées en remplaçant l'optimisation explicite par une fonction *apprise* pour approcher l'application solution. Cette approche déplace la charge de calcul de la résolution en ligne vers l'entraînement hors ligne.

Le but est de construire une fonction $\hat{\pi}_{\phi}(\boldsymbol{\theta})$, habituellement paramétrée par un réseau de neurones, qui envoie l'entrée $\boldsymbol{\theta}$ vers une solution approchée $\hat{z}^\star(\boldsymbol{\theta})$ ou une action de commande $\hat{\mathbf{u}}_0^\star(\boldsymbol{\theta})$. Une fois entraînée, cette application peut être évaluée rapidement à l'exécution, sans qu'il soit nécessaire de résoudre explicitement un problème d'optimisation.

L'optimisation amortie est apparue dans plusieurs contextes :

* En **inférence probabiliste**, où les autoencodeurs variationnels amortissent le calcul des lois a posteriori sur un jeu de données.
* En **méta-apprentissage**, où l'objectif est d'apprendre un modèle qui se généralise d'une tâche à l'autre en intériorisant la manière de s'adapter.
* En **optimisation des hyperparamètres**, où l'apprentissage d'un modèle de substitution peut guider efficacement la recherche dans l'espace des configurations.

Ce point de vue commence aussi à influencer la commande. Des travaux récents étudient comment **amortir les politiques de commande prédictive non linéaire** dans des réseaux de neurones. Les données d'entraînement proviennent de la résolution hors ligne de nombreuses instances du problème de contrôle optimal sous-jacent. La politique neuronale obtenue $\hat{\pi}_\phi$ agit comme un correcteur différentiable à faible latence, capable de se généraliser à de nouvelles situations à l'intérieur de la distribution d'entraînement.

Par rapport à la commande prédictive explicite, qui partitionne l'espace des paramètres et stocke les solutions exactes région par région, la commande amortie lisse le domaine en apprenant globalement une politique approchée. Elle est moins précise, mais elle passe à l'échelle de problèmes de grande dimension où l'énumération des régions est impossible.

L'amortissement par réseau de neurones est avantageux grâce à l'expressivité de ces modèles. La difficulté consiste toutefois à assurer le **respect des contraintes et la sécurité**, difficiles à garantir avec des approximateurs neuronaux sans contraintes. Des approches hybrides tentent de résoudre ce problème en combinant une politique neuronale de démarrage à chaud avec une étape finale de projection, ou en intégrant le réseau dans une couche d'optimisation sous contraintes. D'autres stratégies consistent à apprendre des architectures structurées qui respectent la physique connue ou les symétries de la commande.


## Cadre de l'apprentissage par imitation

Quelle distribution d'états et quelle cible supervisée permettent à un
correcteur approché de reproduire l'optimiseur là où il sera réellement
déployé?
Considérons un horizon fixe $N$ et un vecteur de paramètres $\boldsymbol{\theta}$ qui encode l'état courant, les références et les prévisions. Le correcteur prédictif oracle résout

$$
\begin{aligned}
z^\star(\boldsymbol{\theta}) \in \arg\min_{z=(\mathbf{x}_{0:N},\mathbf{u}_{0:N-1})}
&\; J(z;\boldsymbol{\theta})\\
\text{s.c. }& \mathbf{x}_{k+1}=f(\mathbf{x}_k,\mathbf{u}_k;\boldsymbol{\theta}),\quad k=0..N-1,\\
& g(\mathbf{x}_k,\mathbf{u}_k;\boldsymbol{\theta})\le 0,\; h(\mathbf{x}_N;\boldsymbol{\theta})=0.
\end{aligned}
$$

L'action appliquée est $\pi^\star(\boldsymbol{\theta}) := \mathbf{u}_0^\star(\boldsymbol{\theta})$. Notre but est d'apprendre une application de substitution rapide $\hat{\pi}_\phi:\boldsymbol{\theta}\mapsto \hat{\mathbf{u}}_0 \approx \pi^\star(\boldsymbol{\theta})$, évaluable en quelques microsecondes et éventuellement suivie d'une couche de projection de sécurité.

**Apprentissage supervisé à partir des solutions de l'oracle.**
On échantillonne d'abord des paramètres $\boldsymbol{\theta}^{(i)}$ dans le domaine d'exploitation et on résout hors ligne les problèmes de commande prédictive non linéaire correspondants. Le jeu de données obtenu

$$
\mathcal{D} = \{ (\boldsymbol{\theta}^{(i)},\, \mathbf{u}_0^\star(\boldsymbol{\theta}^{(i)})) \}_{i=1}^M
$$

sert ensuite à entraîner un réseau de neurones $\hat{\pi}_\phi$ en minimisant

$$
\min_\phi \; \frac{1}{M}\sum_{i=1}^M \big\|\hat{\pi}_\phi(\boldsymbol{\theta}^{(i)}) - \mathbf{u}_0^\star(\boldsymbol{\theta}^{(i)})\big\|^2 .
$$

Une fois entraîné, le réseau sert de substitut à l'optimiseur et fournit des évaluations instantanées qui approchent la loi de la commande prédictive.


## Exemple : commande de la perfusion de propofol

Comment un correcteur paramétrique à horizon glissant traduit-il l'état mesuré
d'un patient en une décision de perfusion sous contraintes?

En anesthésie intraveineuse totale, l'hypnotique propofol est administré au
pousse-seringue, et la profondeur de l'anesthésie est suivie au moyen de
l'indice bispectral (BIS), un nombre calculé à partir de
l'électroencéphalogramme. Il va d'environ $97$ chez un patient éveillé à $0$
lorsque l'activité corticale est supprimée, et l'anesthésie générale est
habituellement maintenue entre $40$ et $60$. Fermer la boucle du BIS vers le
pousse-seringue est un problème ancien de la commande prédictive; notre
formulation suit {cite:t}`Sawaguchi2008`. La difficulté ne tient pas à la
dynamique, linéaire à une non-linéarité statique près, mais au patient : deux
patients du même âge et du même poids peuvent demander des concentrations qui
diffèrent du simple au double, l'effet suit la perfusion avec plusieurs
minutes de retard, la chirurgie fait monter le BIS par à-coups que le
correcteur ne voit pas venir, et l'on peut ajouter du médicament, mais jamais
en retirer.

### Modèle du patient

Les quantités de médicament $a_1, a_2, a_3$ (mg) dans un compartiment central
(le sang et les organes bien perfusés) et dans deux compartiments
périphériques (les muscles, puis la graisse) suivent un modèle à trois
compartiments, et une concentration au site d'effet $c_e$ (µg/mL) suit la
concentration plasmatique $a_1/V_1$ avec un retard :

$$
\begin{aligned}
\dot a_1 &= -(k_{10} + k_{12} + k_{13})\,a_1 + k_{21}\,a_2 + k_{31}\,a_3 + u, \\
\dot a_2 &= k_{12}\,a_1 - k_{21}\,a_2, \\
\dot a_3 &= k_{13}\,a_1 - k_{31}\,a_3, \\
\dot c_e &= k_{e0}\,\bigl(a_1/V_1 - c_e\bigr),
\end{aligned}
$$

où $u$ est le débit de perfusion (mg/min), $k_{10} = CL_1/V_1$,
$k_{12} = CL_2/V_1$, $k_{21} = CL_2/V_2$, $k_{13} = CL_3/V_1$ et
$k_{31} = CL_3/V_3$. Les volumes $V_i$ (L) et les clairances $CL_i$ (L/min)
sont ceux de {cite:t}`Schnider1998`, qui dépendent de l'âge, du poids, de la
taille et de la masse maigre, et $k_{e0} = 0{,}456\ \mathrm{min}^{-1}$ vient
de {cite:t}`Schnider1999`. Le BIS est une sigmoïde décroissante de $c_e$, à
laquelle s'ajoute un décalage $w(t)$ dû à la stimulation chirurgicale :

$$
\mathrm{BIS}(t) = B\bigl(c_e(t)\bigr) + w(t), \qquad
B(c) = E_0\left(1 - \frac{c^\gamma}{c^\gamma + C_{50}^\gamma}\right),
$$

avec les valeurs de {cite:t}`Bouillon2004` pour le propofol seul :
$E_0 = 97{,}4$, $C_{50} = 4{,}47$ µg/mL et $\gamma = 1{,}43$. Atteindre
$\mathrm{BIS} = 50$ demande alors $c_e \approx 4{,}3$ µg/mL. C'est plus que
ce qu'un anesthésiste emploierait en pratique, car on administre normalement
un opioïde en même temps, ce qui abaisse le besoin en propofol; nous
l'omettons pour garder une seule commande.

Pour obtenir des patients qui s'écartent du modèle de référence, nous tirons
16 adultes virtuels et multiplions chaque valeur typique par un facteur
log-normal. Les coefficients de variation sont ceux que rapportent
{cite:t}`Schuttler2000` pour les volumes et les clairances (de 37 % à 55 %) et
{cite:t}`Bouillon2004` pour $C_{50}$ (18 %) et $\gamma$ (30 %); pour $k_{e0}$,
nous supposons 40 %. Chaque cas dure une heure. Le décalage $w(t)$ suit le
profil de stimulation de {cite:t}`Struys2004`, tel qu'il est mis en œuvre
dans le Python Anesthesia Simulator {cite:p}`AubouinPairault2023` : de brèves
hausses de $+20$ points de BIS à 10 et à 20 min, un creux à $-20$ à 26 min,
puis une stimulation soutenue de 27 à 56 min avec des pointes allant jusqu'à
$+30$. Le moniteur ajoute un bruit autocorrélé d'écart type 3 points.

### Le correcteur comme programme quadratique paramétrique

Le correcteur connaît l'âge, le poids, la taille et le sexe du patient : il
emploie donc le modèle de Schnider et Bouillon avec ces covariables, mais il
ignore les paramètres propres au patient. Le pousse-seringue reçoit un
nouveau débit toutes les $\Delta = 10$ s. Comme le modèle pharmacocinétique
est linéaire, sa discrétisation exacte sous un débit constant par morceaux
s'écrit $\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k + \mathbf{b}u_k$, avec
$\mathbf{x} = (a_1, a_2, a_3, c_e)$. Comme $B$ est strictement décroissante,
une cible de BIS est une cible de concentration : $\mathrm{BIS} = 50$ si et
seulement si $c_e = B^{-1}(50 - w)$. On peut donc remplacer la poursuite du
BIS par la poursuite d'une concentration, ce qui fait du problème à horizon
glissant un programme quadratique. Sur un horizon de 10 min (60 pas), avec
un débit maintenu 30 s à la fois (20 décisions $u_0, \dots, u_{19}$), le
correcteur résout

$$
\begin{aligned}
\min_{\mathbf{u},\, \mathbf{s} \ge \mathbf{0}} \quad &
\sum_{j=1}^{60} \bigl(\hat c_{e,j} - c_{\text{ref}}\bigr)^2
+ \rho \sum_{i=0}^{19} u_i^2 + \mu \sum_{j=1}^{60} s_j^2 \\
\text{s.c.} \quad & \hat c_{e,j} = \mathbf{f}_j^\top \hat{\mathbf{x}} + \mathbf{g}_j^\top \mathbf{u}, \quad
\hat c_{e,j} \le c_{\max} + s_j, \quad j = 1, \dots, 60, \\
& 0 \le u_i \le u_{\max}, \quad i = 0, \dots, 19,
\end{aligned}
$$

où $\mathbf{f}_j^\top$ et $\mathbf{g}_j^\top$ sont les lignes des matrices de
prédiction construites à partir de $\mathbf{A}$ et de $\mathbf{b}$,
$u_{\max} = 200$ mg/min correspond à 1200 mL/h de propofol à 1 %,
$\rho = 10^{-4}$ et $\mu = 10^3$. Le plafond $c_{\max}$ est le plus petit de
$B^{-1}(40 - \hat w)$, la concentration à laquelle le BIS prédit sortirait de
la plage par le bas, et de 8 µg/mL, environ le double de la concentration
d'entretien, un plafond que nous imposons par choix de conception. C'est une
contrainte souple, car une contrainte d'état peut devenir irréalisable
lorsque l'estimation de $w$ saute et que le médicament déjà administré ne
peut être repris.

D'une résolution à la suivante, seules trois grandeurs changent : l'état
prédit $\hat{\mathbf{x}}$, la cible $c_{\text{ref}} = B^{-1}(50 - \hat w)$ et
le plafond $c_{\max}$. C'est un problème paramétrique au sens du début de ce
chapitre, avec
$\boldsymbol{\theta} = (\hat{\mathbf{x}}, c_{\text{ref}}, c_{\max})$; la
hessienne et les matrices de contraintes sont fixes, de sorte que la
factorisation est réutilisée et que le solveur repart de la solution
précédente.

C'est par le paramètre $\hat w$ que la mesure entre dans la boucle. Le
correcteur propage $\hat{\mathbf{x}}$ avec son propre modèle et le débit qu'il
a appliqué, et filtre l'écart entre le BIS mesuré $y_k$ et sa propre
prédiction :

$$
\hat w_{k+1} = \hat w_k + \alpha\,\bigl(y_k - B(\hat c_{e,k}) - \hat w_k\bigr),
\qquad \alpha = \frac{\Delta}{\tau + \Delta}, \quad \tau = 1\ \text{min}.
$$

L'estimation absorbe à la fois le décalage chirurgical et l'erreur du modèle
de population, qu'un décalage sur le BIS ne permet pas de distinguer. Poser
$\hat w \equiv 0$ donne le même optimiseur sans rétroaction : c'est
l'anesthésie à objectif de concentration au site d'effet sur le modèle de
population, la stratégie en boucle ouverte des pousse-seringues cliniques.

### Résultats

La cellule ci-dessous fait tourner les deux correcteurs sur les 16 patients
virtuels, avec la même suite de bruit pour les deux, et donne les mesures de
performance de {cite:t}`Varvel1992`, calculées sur le BIS sans bruit après
les cinq premières minutes : l'erreur de performance médiane (MDPE, le biais)
et l'erreur de performance absolue médiane (MDAPE), en pourcentage de la
cible.

```{code-cell} python
:tags: [hide-input]
:label: fig-mpc-propofol
:caption: Sixteen virtual patients under the same receding-horizon controller, without BIS feedback (left) and with it (right). Top: the stimulation offset $w(t)$. Second row: noise-free BIS of each patient (thin) and the median (thick); the shaded band is BIS 40 to 60. Third row: median infusion rate and its 10th to 90th percentile band; the first ten-second step reaches about 150 mg/kg/h and is clipped. Bottom: true effect-site concentration of each patient, with the 8 µg/mL cap the controller imposes on its own prediction.

import sys
from pathlib import Path

import numpy as np

code_directory = Path.cwd() / "code"
if str(code_directory) not in sys.path:
    sys.path.insert(0, str(code_directory))
from book_figure_theme import figure_style, show
from propofol_mpc import DT, cohort_figure, experiment, summary_table

pairs, runs = experiment(n=16, seed=6162)      # 16 patients x 2 controllers, 1 h each
table = summary_table(runs)                     # median (min, max) over patients

rows = [("time with BIS in 40-60", "in_band", 100, "%", 0),
        ("time with BIS below 40", "below_40", 100, "%", 0),
        ("MDPE (bias)", "mdpe", 1, "%", 0),
        ("MDAPE", "mdape", 1, "%", 0),
        ("lowest BIS", "min_bis", 1, "", 0),
        ("first time BIS <= 60 (min)", "induction_min", 1, "", 1),
        ("propofol over the hour (mg/kg)", "dose_mg_per_kg", 1, "", 1)]
print(f"{'median (min to max) over 16 patients':38s}{'no feedback':>22s}{'BIS feedback':>22s}")
for name, key, scale, unit, digits in rows:
    cells = []
    for c in ("open_loop", "feedback"):
        med, lo, hi = (scale * v for v in table[c][key])
        cells.append(f"{med:.{digits}f}{unit} ({lo:.{digits}f} to {hi:.{digits}f})")
    print(f"{name:38s}{cells[0]:>22s}{cells[1]:>22s}")
induction = [r.u[:12].sum() * DT / r.meta["weight"] for r in runs["feedback"]]
print(f"\npropofol given in the first 2 min: {np.median(induction):.1f} mg/kg "
      f"(range {min(induction):.1f} to {max(induction):.1f})")
t = runs["feedback"][0].t
early = (t >= 5) & (t < 10)                     # before the first stimulus
for c in ("open_loop", "feedback"):
    medians = [np.median(r.bis_true[early]) for r in runs[c]]
    print(f"{c}: median BIS from 5 to 10 min ranges from {min(medians):.0f} to {max(medians):.0f}")

with figure_style():
    fig = cohort_figure(runs)
show(fig, alt="BIS, infusion rate and effect-site concentration for 16 virtual patients, "
              "without and with BIS feedback")
```

Sans rétroaction, le correcteur applique ce que dit le modèle de population,
et les patients se dispersent. Les deux correcteurs partent du même plan
fondé sur le modèle, une médiane de 1,2 mg/kg pendant les deux premières
minutes. Avant la première stimulation, le BIS médian des patients va de 32
à 60 sans rétroaction, contre 46 à 52 avec rétroaction, et un patient
n'atteint un BIS de 60 qu'à la 23e minute. La stimulation fait ensuite monter
toutes les courbes de la même quantité, car rien dans la boucle n'y réagit.
Avec rétroaction, le décalage estimé absorbe l'erreur du modèle en quelques
minutes : le biais disparaît presque et l'erreur absolue médiane est à peu
près réduite de moitié. Le panneau des débits montre ce que cela coûte :
chaque pointe de stimulation reçoit une pointe de médicament en réponse.

La rétroaction n'élimine pas deux sortes d'erreurs, et toutes deux découlent
de la structure du problème plutôt que du réglage. Le BIS monte en flèche au
début de chaque stimulation, car le site d'effet répond avec une constante de
temps d'environ deux minutes et aucune perfusion ne peut faire monter $c_e$
plus vite. Et lorsqu'une stimulation prend fin, le BIS passe sous 40, car le
médicament donné pour la contrer est encore dans l'organisme : l'optimiseur
arrête le pousse-seringue ($u_i = 0$, la borne inférieure est active) et
attend l'élimination. L'asymétrie de la contrainte sur la commande, du
médicament qui entre mais ne sort pas, explique pourquoi le temps passé sous
40 n'est pas plus court avec rétroaction que sans. Enfin, le plafond de
8 µg/mL est atteint pour les patients les plus résistants pendant les plus
longues stimulations. Le correcteur accepte alors un BIS au-dessus de 60
plutôt que d'augmenter encore la concentration, un compromis qui relève de
l'énoncé du problème et non du solveur.

La relecture ci-dessous montre un patient à la fois. Les courbes en tirets
sont le plan calculé à la dernière minute entière : le BIS et la
concentration au site d'effet prédits pour les dix minutes suivantes, et le
débit prévu. Le correcteur recalcule son plan toutes les dix secondes à
partir de nouveaux $\hat{\mathbf{x}}$ et $\hat w$ et n'en applique que les
dix premières secondes; la relecture n'affiche qu'un plan par minute.

:::{iframe} ../interactive/propofol-infusion.html
:label: fig-propofol-replay
:width: 100%
:title: Perfusion de propofol : relecture d'un patient virtuel
:class: propofol-infusion-replay
:placeholder: _static/propofol_infusion/cohort.svg

Un patient virtuel sous l'un ou l'autre correcteur. À gauche : où se trouve
le médicament à l'instant choisi (les réservoirs se remplissent en proportion
de la concentration), le BIS mesuré, et les paramètres du patient à côté de
ceux que suppose le correcteur. À droite : le BIS sans bruit (trait épais) et
mesuré (trait fin), le débit de perfusion et la concentration au site
d'effet, avec l'autre correcteur en gris et le plan courant en tirets. Dans
le livre en ligne, la figure rejoue le cas minute par minute.
:::

## Synthèse et perspectives

L'optimisation paramétrique traite les problèmes successifs de commande
prédictive comme les membres d'une même famille plutôt que comme des programmes
non linéaires sans lien entre eux. Les mises à jour par sensibilité, les pas de
prédiction-correction et les approximations apprises du correcteur échangent du
temps d'optimisation en ligne contre de l'erreur d'approximation et la
nécessité de détecter un changement d'ensemble actif ou de régime de
fonctionnement.

La commande prédictive a maintenant produit un comportement en boucle fermée en
résolvant un nouveau problème à horizon fini après chaque observation. Des
décisions conditionnelles à l'état peuvent-elles plutôt être calculées pour
toute une famille d'états possibles avant que l'état suivant soit connu?
La [programmation dynamique à horizon fini](finite-horizon-dp.md) amorce cette
seconde construction de la rétroaction.
