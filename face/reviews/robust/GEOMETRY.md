# Is a two-view score evidence of a personal manifold?

**The proposed rule can be computed exactly from three ordinary cosine similarities.** It can help verification while leaving the interpretation of pose unresolved. Its main ingredients have close precedents in client-specific calibration and nearest feature lines.

## What the score observes

Write $x=q^\top a$, $y=q^\top b$ and $C=a^\top b$ for a unit query and two unit enrollment embeddings. For distinct, non-antipodal endpoints,

$$
M=\frac{x+y}{\sqrt{2+2C}}, \qquad D^2=\frac{(x-y)^2}{2(1-C)}.
$$

Endpoint order disappears. The squared projection measures how unequally the query matches the two references, relative to how different those references are. Pose, illumination and expression can all create unequal matches. The [numerical identity check](../../tests/test_axis_audit.py) compares the two implementations.

These three cosines specify the complete Gram matrix of the three vectors. Two such triples with identical Gram matrices are related by an orthogonal transformation on their spans. Any score invariant to a common orthogonal transformation must give the two triples the same answer. With the same three embeddings, a more complex function of distances alone can change the decision boundary but cannot tell which physical change gave rise to the differences. A pose measurement, shared learned directions or independent views could provide additional evidence.

## Three interpretations to test against each other

**Template-specific calibration.** The rule $M-0.1C>\tau$ is exactly $M>\tau+0.1C$. An enrollment pair with $C=0.2$ needs 0.05 less cosine to pass than one with $C=0.7$. The same shift applies to every genuine and impostor probe compared with that enrollment. It can redistribute errors across templates without changing any single template's own ROC. That is why [the audit](README.md) checks error concentration and equalizes false accepts per template.

For two photos, matching either against the other gives the same leave-one-out genuine score C. [Tistarelli and Poh, CVPR 2012](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/339_P3A-28.pdf#page=3) studied client-specific calibration using genuine and impostor statistics. [Tulyakov et al., BTAS 2008](https://www.acsu.buffalo.edu/~tulyakov/papers/tulyakov_BTAS08_EnrolleeSpecificCombinations.pdf#page=3) discuss normalization with enrollment-specific impostor scores. Our Z normalization measures each template's impostor mean and standard deviation on an independent photo cohort. It does not implement the entire discriminative calibrator in the first paper.

**Line geometry.** Let $m=\mathrm{unit}(a+b)$, $d=\mathrm{unit}(a-b)$ and $R=\sqrt{(1+C)/2}$. The affine line through the two photos is $Rm+td$. Its closest point to $q$ occurs at $t=D$. Expanding the squared distance gives

$$
-\mathrm{dist}^2(q,\mathrm{line}(a,b))=2RM+D^2-R^2-1.
$$

The [nearest feature line](https://www.dsp.utoronto.ca/juwei/Publication/IEEE_NN.pdf) thus already combines a squared projection with a negative enrollment-similarity term. The coefficient of M varies with C. This distinguishes the exact line from both our fitted score and the short spherical arc. A good result against mean pooling by itself gives weak evidence for novelty.

**Spherical uncertainty.** The length of the enrollment sum is $2R$. With a uniform latent direction and a common von Mises–Fisher concentration, [probabilistic spherical discriminant analysis](https://www.fit.vut.cz/research/group/speech/public/publi/2022/brummer_interspeech2022_probabilistic.pdf#page=3) uses the lengths of the enrollment sum, query and their combined sum. For one unit query, the last length is $\sqrt{1+4R^2+4RM}$. This model can use M and C without observing D². It was proposed for speaker embeddings. Here it serves as a probabilistic control on the same frozen face vectors. See the [comparison](prior/README.md).

## A geometric failure mode

In the plane of the two references take $q=\cos\theta\,m+\sin\theta\,d$. Up to a constant the score is

$$
s(\theta)=\cos\theta+\beta\sin^2\theta.
$$

The second derivative at zero is $2\beta-1$. With the frozen $\beta=1$, a query at the center scores 1 while a query **60 degrees away in embedding space** scores 1.25. This is an analytic example, not a physical yaw angle or an estimate of typical query scores. Even as the endpoint separation tends to zero, the normalized direction retains unit weight. The direction itself is undefined at exact coincidence.

Two diagnostics follow without tuning. At $\beta=0.5$ the center becomes a maximum. Using the unnormalized endpoint score variance $(x-y)^2/4=(1-C)D^2/2$ also makes the added evidence vanish as the two photos converge. The [shape test](shape/README.md) examines these controls on previously seen data. The [CFP audit](profile/README.md) checks actual impostors near the threshold.

## A more discriminating research question

Does a direction measured on **one recording day** predict which way embeddings move on **another day** for the same person, after removing the population response to the same change of pose? This requires measured movements with repeated cameras, poses and conditions. Match wrong-person controls on view span and image quality, compare against a shared feature-conditioned predictor, and score held-out verification at matched per-template error budgets. That tests a repeatable response beyond the three-cosine score. The small [webcam panel](days/README.md) can check transfer, but it has too little headroom to settle the question.
