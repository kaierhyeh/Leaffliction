# Leaffliction : guide pas à pas

Un plan de route pour le projet : les étapes dans l'ordre, ce qu'il faut apprendre pour chacune, les outils, et les pièges.
Le guide donne des pistes et des mots-clés, pas de code. L'implémentation reste à toi.

> Ce fichier est un document personnel. Le sujet dit que **seuls tes programmes et `signature.txt`** doivent être dans le repo de rendu : ne push pas ce guide (ou ajoute-le au `.gitignore`).

---

## Vue d'ensemble

| # | Étape | Livrable | Difficulté |
|---|-------|----------|------------|
| 0 | Environnement et dataset | venv, dépendances, dataset téléchargé | ★☆☆ |
| 1 | Analyse du dataset | `Distribution.py` | ★☆☆ |
| 2 | Augmentation | `Augmentation.py` + `augmented_directory` | ★★☆ |
| 3 | Transformations | `Transformation.py` | ★★★ (PlantCV) |
| 4 | Entraînement | `train.py` → `.zip` (modèle + images) | ★★★ |
| 5 | Prédiction | `predict.py` | ★★☆ |
| 6 | Rendu | `signature.txt`, préparation de la défense | ★☆☆ |

L'ordre compte : chaque partie réutilise la précédente. Distribution sert à constater le déséquilibre, Augmentation le corrige, Transformation fournit des fonctions réutilisables pour train et predict.

**Conseil d'architecture dès le départ** : écris tes fonctions (augmentations, transformations, chargement d'images) dans des **modules importables**, pas seulement dans des scripts. `train.py` et `predict.py` vont en réutiliser une partie.

---

## Étape 0 : environnement et dataset

### À faire
1. Récupérer le dataset fourni par 42. C'est généralement `leaves.zip` : des images de feuilles de **pomme** et de **raisin** (issues du dataset PlantVillage), environ 8 classes.
2. Choisir une version de Python **compatible avec toutes les libs**. PlantCV, TensorFlow et PyTorch sont souvent en retard sur les dernières versions de Python : vise **3.11 ou 3.12**. Ta machine a une version récente par défaut, donc installe une version plus ancienne via `pyenv`, `uv` ou Homebrew.
3. Créer un environnement virtuel et un `requirements.txt` (qui, lui, peut aller dans le repo).
4. Installer `flake8` et prendre l'habitude de le lancer régulièrement (`alias norminette_python=flake8`).
5. Placer le dataset **en dehors du repo Git**, ou l'ajouter au `.gitignore` dès maintenant. Le push du dataset est interdit.

### À apprendre
- `venv` / `pip` / `requirements.txt` (ou `uv`)
- `.gitignore`
- La structure du dataset : `find . -maxdepth 2`, le nombre d'images par dossier, les formats et la taille des images (souvent 256×256)

### Libs à prévoir
`numpy`, `matplotlib`, `opencv-python`, `Pillow`, `plantcv`, `scikit-learn`, plus un framework de deep learning (voir l'étape 4).

---

## Étape 1 : `Distribution.py` (analyse du dataset)

### Objectif
Prendre un dossier (ex. `./Apple`), compter les images dans chaque sous-dossier, et afficher un **pie chart** et un **bar chart**. Les labels sont les noms des sous-dossiers.

### À apprendre
- **Parcours de fichiers** : `pathlib.Path` (`iterdir`, `glob`, `rglob`) ou `os.walk`. Filtrer par extension (`.jpg`, `.JPG`, `.png`… attention à la casse).
- **Arguments CLI** : `sys.argv` ou mieux `argparse` (tu en auras besoin partout).
- **Matplotlib** : `plt.subplots` pour afficher les deux graphiques côte à côte, `ax.pie` (option `autopct` pour les pourcentages), `ax.bar`, titres et rotation des labels.

### Points d'attention
- « Pour chaque type de plante » : si on te donne un dossier qui contient Apple **et** Grape, sépare l'affichage par plante.
- Gère les erreurs : dossier inexistant, dossier vide, fichiers qui ne sont pas des images. **Un crash = 0.**
- Note le **déséquilibre** entre classes : c'est la justification de l'étape 2. Retiens la taille de la classe la plus grande.

---

## Étape 2 : `Augmentation.py` (équilibrer le dataset)

### Objectif
- **Mode image** : pour une image donnée, générer et **afficher 6 augmentations** (Flip, Rotate, Skew, Shear, Crop, Distortion, ou d'autres), et les sauvegarder sous le nom `image (1)_Flip.JPG`, etc.
- **Mode dataset** : augmenter les classes minoritaires jusqu'à ce que toutes aient environ le même nombre d'images, et produire un `augmented_directory`.

### À apprendre
- **Transformations géométriques** :
  - Flip : miroir horizontal ou vertical.
  - Rotation : angle, centre, gestion des bords (remplissage).
  - **Transformation affine** : c'est elle qui donne le shear, le skew et la rotation. Comprends la matrice 2×3.
  - **Transformation de perspective** : un skew plus réaliste, avec une matrice 3×3 calculée à partir de 4 points.
  - Crop + resize : zoom.
  - Distortion : déformation élastique, distorsion en barillet ou par grille (`remap`).
- **Outils possibles** :
  - OpenCV : `cv2.flip`, `cv2.getRotationMatrix2D`, `cv2.warpAffine`, `cv2.getPerspectiveTransform`, `cv2.warpPerspective`, `cv2.remap`.
  - Pillow : `ImageOps.mirror`, `Image.rotate`, `Image.transform`.
  - Des libs dédiées existent (`albumentations`, `torchvision.transforms`). Elles sont pratiques, mais coder les transformations à la main avec OpenCV te fera mieux comprendre, et l'évaluateur peut te poser des questions dessus.
- **Aléatoire contrôlé** : `random.seed` / `numpy.random.default_rng(seed)` pour des résultats reproductibles.

### Points d'attention
- **Noms de fichiers avec espaces et parenthèses** (`image (1).JPG`) : utilise `pathlib` (`stem`, `suffix`) et mets les chemins entre guillemets dans le shell.
- **Stratégie d'équilibrage** : pour chaque classe, calcule combien d'images manquent par rapport à la plus grande, puis génère ce nombre d'augmentations en tirant des images sources au hasard.
- Ne modifie pas le dataset d'origine sans copie : travaille sur une **copie** (`shutil.copytree`) qui devient `augmented_directory`.
- ⚠️ **Fuite de données (data leakage)** : si tu augmentes **avant** de séparer train et validation, des variantes d'une même image se retrouvent dans les deux sets. L'accuracy de validation est alors gonflée artificiellement, ce que le sujet qualifie de « suspect ». **Fais le split train/validation AVANT d'augmenter, et n'augmente que le train.** Réfléchis à ça dès maintenant, même si le split n'apparaît qu'en partie 4.

---

## Étape 3 : `Transformation.py` (extraction de caractéristiques)

C'est la partie la plus déroutante, à cause de PlantCV. Prévois du temps pour lire la doc.

### Objectif
- **Mode image** : afficher au moins 6 transformations. L'exemple du sujet : Original, Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram.
- **Mode dossier** : `-src dossier -dst destination [options]` sauvegarde les transformations au lieu de les afficher.
- Un `-h` propre avec `argparse`.

### À apprendre (concepts)
- **Espaces de couleur** : RGB/BGR (OpenCV charge en **BGR** !), HSV, **LAB**. Les canaux comme `a` (vert-magenta) en LAB ou la saturation en HSV séparent très bien une feuille du fond.
- **Seuillage (thresholding)** : binaire, Otsu, triangle. Il transforme un canal en masque noir et blanc.
- **Morphologie** : érosion, dilatation, ouverture et fermeture, `fill` pour boucher les trous du masque.
- **Masque** : appliquer un masque binaire à l'image pour isoler la feuille.
- **Contours et ROI** : trouver l'objet principal et définir une région d'intérêt.
- **Analyse de forme** : aire, périmètre, enveloppe convexe, ellipse, etc.
- **Pseudolandmarks** : des points répartis le long des bords de la feuille qui décrivent sa forme.
- **Histogramme de couleur** : la distribution des intensités par canal (RGB, HSV, LAB) sur la zone masquée.

### Outils
- **PlantCV v4** (vérifie la version : l'API a beaucoup changé entre la v3 et la v4, et beaucoup de tutos en ligne sont en v3). Modules et fonctions à explorer :
  - `pcv.readimage`, `pcv.params.debug` (très utile pour visualiser chaque étape)
  - `pcv.rgb2gray_lab` / `pcv.rgb2gray_hsv`
  - `pcv.threshold.binary` / `pcv.threshold.otsu`
  - `pcv.fill`, `pcv.gaussian_blur`, `pcv.apply_mask`
  - `pcv.roi.rectangle`, `pcv.roi.filter`
  - `pcv.analyze.size`, `pcv.analyze.color`
  - `pcv.homology.x_axis_pseudolandmarks`
- Les **tutoriels officiels PlantCV** (« VIS tutorial », « Single plant RGB image workflow ») correspondent presque exactement à ce qu'on te demande. Commence par là.
- Matplotlib pour afficher la grille d'images (`plt.subplots` sur 2 ou 3 lignes), et `cv2.imwrite` ou `pcv.print_image` pour sauvegarder.

### Points d'attention
- Trouve d'abord un **pipeline de masque qui marche sur la majorité des images** (canal + seuil + fill). Toutes les autres transformations en dépendent.
- Les feuilles malades ont des taches brunes : un seuil trop strict sur le vert va « trouer » le masque. Teste sur toutes les classes.
- Le mode dossier doit traiter correctement de **petits datasets** (le sujet le précise) et ne pas crasher sur une image ratée.
- Isole tes transformations dans des fonctions pures (image → image) pour pouvoir les réutiliser dans `train.py` et `predict.py`.

---

## Étape 4 : `train.py` (classification)

### Objectif
Prendre un dossier, préparer les images (augmentation et/ou transformation), entraîner un modèle, et produire un **`.zip`** qui contient le modèle entraîné **et** les images augmentées ou transformées. L'accuracy de validation doit être **> 90 % sur au moins 100 images**.

### Choix du modèle : recommandation

| Approche | Avantages | Inconvénients |
|----------|-----------|---------------|
| **CNN simple (PyTorch ou Keras)** ✅ | Atteint > 90 % facilement sur ce dataset, apprend seul les « caractéristiques des maladies », c'est l'approche attendue par la plupart des correcteurs | Il faut apprendre les bases des CNN, et l'entraînement prend du temps |
| ML classique (scikit-learn sur des features PlantCV) | Rapide, réutilise la partie 3, facile à expliquer | Plus dur de dépasser 90 % sur 8 classes, beaucoup de feature engineering |
| Transfer learning (ResNet/MobileNet pré-entraîné) | Très haute accuracy, rapide | Peut être perçu comme « pas ton modèle » en défense, à éviter ou à justifier |

**Recommandation : un petit CNN entraîné from scratch**, avec **PyTorch** ou **Keras**.
- **Keras** : moins de code, `image_dataset_from_directory` fait le chargement et le split pour toi. C'est le chemin le plus rapide.
- **PyTorch** : plus explicite (tu écris la boucle d'entraînement), donc plus formateur. Sur Mac Apple Silicon, l'accélération GPU passe par le backend `mps`.

Tes bases en ML (descente de gradient, loss, perceptron multicouche) suffisent. Il te manque surtout la partie convolution.

### À apprendre
- **Convolutions** : filtre/kernel, stride, padding, feature maps, **pooling**. Pourquoi un CNN marche mieux qu'un MLP sur des images.
- **Architecture type** : 3 à 4 blocs [Conv → ReLU → MaxPool], puis Flatten ou GlobalAveragePooling, puis Dense, puis Softmax (8 sorties).
- **Entraînement** :
  - loss *categorical cross-entropy*, optimiseur **Adam**, learning rate
  - epochs, batch size
  - normalisation des pixels (0-1), resize (ex. 128×128 pour aller plus vite)
- **Overfitting** : savoir le reconnaître (la loss de train baisse, celle de validation remonte) et le combattre (Dropout, data augmentation, early stopping, BatchNorm).
- **Évaluation** : accuracy, **matrice de confusion** (`sklearn.metrics.confusion_matrix`), courbes de loss et d'accuracy.
- **Sauvegarde du modèle** : `.pt` / `state_dict` (PyTorch) ou `.keras` (Keras). Sauvegarde aussi la **liste des classes** (ex. un JSON) pour que `predict` puisse traduire un indice en nom de maladie.
- **Création du zip** : module `zipfile` de Python, ou `shutil.make_archive`.

### Pipeline recommandé
1. Lister les images et leurs labels (nom du sous-dossier).
2. **Split stratifié** train/validation, ex. 80/20 (`sklearn.model_selection.train_test_split(..., stratify=labels)`). Vérifie qu'il y a **≥ 100 images de validation**.
3. Augmenter **uniquement le train** pour l'équilibrer (réutilise l'étape 2).
4. (Optionnel) Appliquer des transformations de l'étape 3, ex. le masque pour retirer le fond. Si tu le fais à l'entraînement, il faudra **exactement la même chose en prédiction**.
5. Entraîner, suivre l'accuracy de validation à chaque epoch, garder le meilleur modèle.
6. Afficher ou logger l'accuracy finale de validation, pour pouvoir la **prouver en défense**.
7. Écrire le zip : modèle, classes, images augmentées ou transformées. Garde aussi une trace de quelles images sont en validation (ex. un dossier `validation/` séparé dans le zip, ou une liste), pour pouvoir le démontrer.

### Points d'attention
- **Seed fixe** pour la reproductibilité du split et de l'entraînement.
- Le dataset de raisin et celui de pomme peuvent être entraînés séparément (deux modèles) ou ensemble (un modèle à 8 classes). Les deux se défendent : choisis et justifie.
- L'entraînement peut prendre du temps : commence avec des images petites (64 ou 128 px) et peu d'epochs pour valider le pipeline, puis augmente.
- « Make sure you don't have any knowledge about the validation set » : ne règle jamais tes hyperparamètres en regardant les images de validation une par une. Utilise la validation uniquement pour mesurer.

---

## Étape 5 : `predict.py`

### Objectif
`./predict.py chemin/vers/image.JPG` charge le modèle, affiche **l'image originale et l'image transformée** côte à côte, et affiche la **classe prédite** (ex. dans le titre de la figure).

### À apprendre
- Recharger un modèle sauvegardé (mode évaluation : `model.eval()` + `torch.no_grad()` en PyTorch).
- Appliquer **le même preprocessing qu'à l'entraînement** (resize, normalisation, masque…). C'est la cause n°1 de prédictions absurdes.
- `argmax` sur la sortie softmax, puis conversion de l'indice en nom de classe.

### Points d'attention
- Décide si `predict` lit directement dans le `.zip` (`zipfile` permet de lire sans extraire) ou dans un dossier extrait. Ne **re-zippe jamais** le fichier après avoir calculé la signature : le hash changerait.
- Bonus utile en défense : un mode qui prend un **dossier** (ex. ton set de validation) et affiche l'accuracy globale. C'est le moyen le plus simple de prouver les 90 %.

---

## Étape 6 : rendu et défense

### `signature.txt`
1. Générer le `.zip` final avec `train.py` (dataset augmenté + modèle).
2. `shasum nom.zip > signature.txt` (sur Mac).
3. Push **uniquement** le code, `signature.txt` (et éventuellement `requirements.txt`). **Jamais le dataset ni le zip.**
4. Garde le zip en lieu sûr et **ne le modifie plus**. En défense, l'évaluateur recalcule le sha1 : s'il diffère, la note est 0. Une simple ouverture/réécriture par un outil, ou un ré-entraînement, change le hash.

### Checklist avant la défense
- [ ] `flake8` sans erreur sur tous les fichiers
- [ ] Tous les programmes ont un `-h` clair
- [ ] Aucun crash : mauvais chemin, fichier non-image, dossier vide, image corrompue
- [ ] `Distribution` fonctionne sur chaque dossier du dataset
- [ ] `Augmentation` affiche et sauvegarde les 6 variantes avec les bons noms
- [ ] `Transformation` affiche ≥ 6 transformations (mode image) et sauvegarde en mode `-src/-dst`
- [ ] Fonctionne sur un **petit dataset** fourni par l'évaluateur
- [ ] Accuracy de validation > 90 % démontrable, sur ≥ 100 images non vues à l'entraînement
- [ ] `signature.txt` correspond au zip
- [ ] Environnement installé et testé **avant** l'évaluation (goinfre si tu es sur les machines du cluster)
- [ ] Tu sais expliquer : chaque augmentation, chaque transformation PlantCV, l'architecture du CNN, comment tu as évité le data leakage et l'overfitting

---

## Planning indicatif

| Phase | Durée estimée |
|-------|---------------|
| Setup + Distribution | 0,5 à 1 jour |
| Augmentation | 1 à 2 jours |
| Transformation (lecture de la doc PlantCV comprise) | 2 à 4 jours |
| Apprentissage des CNN + train | 3 à 5 jours |
| predict + nettoyage + signature | 1 jour |

## Ressources à chercher
- **Doc PlantCV** : tutoriels « VIS / RGB single plant workflow », pages `analyze`, `homology`, `threshold`.
- **OpenCV-Python tutorials** : « Geometric Transformations of Images », « Morphological Transformations », « Changing Colorspaces », « Thresholding ».
- **CNN** : le cours CS231n de Stanford (notes sur les ConvNets) ; le tutoriel PyTorch « Training a Classifier » (CIFAR-10) ou le tutoriel Keras « Image classification from scratch ».
- **Overfitting et data leakage** : le guide scikit-learn « Common pitfalls and recommended practices ».
- **PlantVillage dataset** : le papier d'origine, pour comprendre les classes et les résultats attendus.
