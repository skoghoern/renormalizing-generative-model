# From pixels to planning: scale-free active inference

### Authors:

Karl Friston, Conor Heins, Tim Verbelen, Lancelot Da Costa, Tommaso Salvatori, Dimitrije Markovic, Alexander Tschantz, Magnus Koudahl, Christopher Buckley, Thomas Parr.

## ABSTRACT

This paper describes a discrete state-space model—and accompanying methods—for generative modelling. This model generalises partially observed Markov decision processes to include paths as latent variables, rendering it suitable for active inference and learning in a dynamic setting. Specifically, we consider deep or hierarchical forms using the renormalisation group. The ensuing renormalising generative models (RGM) can be regarded as discrete homologues of deep convolutional neural networks or continuous state-space models in generalised coordinates of motion. By construction, these scale-invariant models can be used to learn compositionality over space and time, furnishing models of paths or orbits; i.e., events of increasing temporal depth and itinerancy. This technical note illustrates the automatic discovery, learning and deployment of RGMs using a series of applications. We start with image classification and then consider the compression and generation of movies and music. Finally, we apply the same variational principles to the learning of Atari-like games.

Keywords: active inference; active learning; Bayesian model selection; renormalisation group;compression; structure learning; RG-flow

## INTRODUCTION

This paper considers the use of discrete state-space models as generative models for classification,compression, generation, prediction and planning. The inversion of such models can be read as inferring the latent causes of observable outcomes or content. When endowed with the consequences of action,

they can be used for planning as inference (Attias, 2003; Botvinick and Toussaint, 2012; Da Costa et al., 2020). This allows one to cast any classification, prediction, or planning problem as an inference problem that—under active inference—reduces to maximising model evidence. However, applications of active inference have been largely limited to small-scale problems. In this paper, we consider one solution to the implicit scaling problem; namely, the use of scale-free generative models and the renormalisation group (Cardy, 2015; Cugliandolo and Lecomte, 2017; Hu et al., 2020; Lin et al., 2017; Schwabl, 2002; Vidal, 2007; Watson et al., 2022). The contribution of this paper is to consider discrete models that are renormalisable in state-space and time.

Specifically, this paper explores the use of generalised Markov decision processes as discrete models apt for compressing data, generating content or planning. The generalisation in question rests on equipping a standard (partially observed) Markov decision process with random variables called paths. This affords an expressive model of dynamics, in which transitions among states are conditioned upon paths, which themselves can have lawful transitions. This generalisation becomes particularly important when composing Markovian processes in a deep or hierarchical architecture; e.g., (Friston et al., 2017b). This follows from the use of states at one level to generate the initial conditions and paths at a lower level. In effect, this means that states generate paths, which generate states, which generate paths, and so on; furnishing trajectories with deep, semi-Markovian structure: e.g., (Marković et al., 2022). Their recursive aspect speaks to a definitive feature of the generative models considered in this paper—renormalisability.

Intuitively, renormalisability rests on a renormalisation group (RG) operator, which takes a description of the system at hand (e.g., an action, partition function, etc.), and returns a coarse-grained version that retains the properties of interest, while discarding irrelevant details (Cardy, 2015; Schwabl, 2002; Watson et al., 2022). For excellent overviews of the renormalisation group in machine learning, please see (Hu et al., 2020) and (Mehta and Schwab, 2014). See also (Lin et al., 2017) who appeal to the renormalisation group to formalise the claim that: “when the statistical process generating the data is of a certain hierarchical form prevalent in physics and machine learning, a deep neural network can be more efficient than a shallow one.” Crucially, any random dynamical system with sparse coupling—and an implicit Markov blanket partition (Sakthivadivel, 2022)—is renormalisable (Friston, 2019). Therefore, any generative model that recapitulates ‘the statistical process generating the data’ must be renormalisable.

In what follows, we illustrate applications of the same renormalising generative model (RGM) in several settings. The universality of this model calls upon the apparatus of the renormalisation group.In brief, its deep structure ensures that each level can be renormalised to furnish the level above. The renormalisation group requires that the functional form of the dynamics (e.g., belief updating) is conserved over levels or scales. This is assured in variational inference; in the sense that the inference

process itself can be cast as pursuing a path of least action (Friston et al., 2023a), where action is the path integral of variational free energy: c.f., (Mehta and Schwab, 2014). The only thing that changes between levels are the parameters of the requisite action (e.g., sufficient statistics of various probability distributions). The relationship between the parameters at one level and the next rests on an RG operator that entails a grouping and dimension reduction, i.e., coarse graining or scaling transformation. By choosing the right kind of RG operator, one can effectively dissolve the scaling problem. In short, by ensuring each successive level of a deep generative model is renormalisable, one can—in principle—generate data at any scale. And, implicitly, infer or learn the causes of those data. The notion of scale invariance is closely related to universality, licensing the notion of a universal generative model.

Instances of the renormalisation group abound in natural and machine learning: for example, the cortical visual hierarchy in the brain, with progressive enlargement of spatiotemporal receptive fields as one ascends hierarchical levels or scales (Angelucci and Bullier, 2003; Hasson et al., 2008; Zeki and Shipp, 1988). The same kind of architectures—associated with deep convolutional neural networks—could almost be definitive of deep models and learning (Hu et al., 2020; Lin et al., 2017). Here, we pay special attention to the implications of universality and scale-invariance for specifying the structural form of generative models and illustrate the ensuing efficiency when deployed in some typical use cases.

This paper comprises four sections. The first rehearses the variational procedures or methods used in active inference, learning and selection, with a special focus on the selection of hierarchical model structures that can be renormalised. In brief, active inference, learning and selection speaks to the distinct sets of unknown variables that constitute a generative model; namely, latent states, parameters and structure. On this view, model inversion corresponds to (Bayesian) belief updating at each of these levels, by minimising variational free energy; i.e., maximising an evidence lower bound (Winn and Bishop, 2005). The active part of inference, learning and selection arises operationally through selecting or choosing those actions that minimise expected free energy, which can be decomposed in number of ways that subsume commonly used objective functions in statistics and machine learning (Da Costa et al., 2020). The dénouement of this section considers the structural form of renormalising architectures, illustrated by successive elaborations in the remaining sections.

The second section starts with a simple application to models of static images that can be read as a form of image compression; i.e., maximising model evidence via minimising model complexity through the compression afforded by successive block-spin transformations (Vidal, 2007). The implicit sample efficiency is showcased by application to the MNIST digit classification problem. This application foregrounds the representational nature of the generative model, moving from a place-coded representation at lower levels to an object-centred representation (i.e., digit classes) at the highest level. The next section uses the same methods to illustrate renormalisation over time, i.e., modelling paths or sequences of increasing temporal depth at successively higher levels. This application can be regarded

as a form of video compression—illustrated using short movies files—that can be used to recognise sequences of events or generate sequences in response to a prompt. In contrast to the object-centred representations—afforded by application to static images—this section speaks to event-based compression; suitable for classifying or generating visual or auditory scenes. The next section leverages the ability to classify or generate sequences by applying the same methods to sound files, illustrated using birdsong and music. The final section turns to planning and agency by using an RGM to learn and play (Atari-like) games. This application involves equipping the generative model with the capacity to act; namely, to realise the predicted consequences of action, where these predictions are based upon a fast form of structure learning, effectively evincing a one-shot learning of expert play.

Although the focus on renormalisation inherits from the physics of universal phenomena (Schwabl,2002; Vidal, 2007), we highlight the biomimetic aspects of inference and learning that emerge under these models. The implication here is that natural intelligence may have evolved renormalising structures just because the world features universal phenomena, such as scale-invariance. This is not a machine learning paper because the objective in active inference is to maximise model evidence. We therefore refrain from benchmarking any of the examples in terms of performance or accuracy.However, it should be self-evident that the methods on offer are generally more sample efficient than extant (machine) learning schemes.

## 0. Active Inference, Learning and Selection

This section overviews the model used in the numerical studies of subsequent sections. This model generalises a partially observed Markov decision process (POMDP) by equipping it with random variables called paths that ‘pick out’ dynamics or transitions among latent states. These models are designed to be composed hierarchically, in a way that introduces a separation of temporal scales.

### Generative models

Active inference rests upon a generative model of observable outcomes. This model is used to infer the most likely causes of outcomes in terms of expected states of the world. These states (and paths) are latent or hidden because they can only be inferred through observations. Some paths are controllable,in that they can be realised through action. Therefore, certain observations depend upon action (e.g.,where one is looking), which requires the generative model to entertain expectations about outcomes under different combinations of actions (i.e., policies)<Footnote 2/>. These expectations are optimised by minimising variational free energy. Crucially, the prior probability of a policy depends upon its expected free energy. Having evaluated the expected free energy of each policy, the most likely action is selected and the implicit perception-action cycle continues (Parr et al., 2022).

Figure 1 provides an overview of the generative model considered in this paper. Outcomes at any time depend upon hidden states, while transitions among hidden states depend upon paths. Note that paths are random variables, that may or may not depend upon action. The resulting POMDP is specified by a set of tensors. The first set A, maps from hidden states to outcome modalities; for example, exteroceptive (e.g., visual) or proprioceptive (e.g., eye position) modalities. These parameters encode the likelihood of an outcome given their hidden causes. The second set B encodes transitions among the hidden states of a factor, under a particular path. Factors correspond to different kinds of causes; e.g., the location versus the class of an object. The remaining tensors encode prior beliefs about paths C, and initial conditions D and E. The tensors are generally parameterised as Dirichlet distributions, whose sufficient statistics are concentration parameters or Dirichlet counts, which count the number of times a particular combination of states and outcomes has been inferred. We will focus on learning the likelihood model, encoded by Dirichlet counts, a.

<Footnote 2>
In this setting a policy is not a sequence of actions but a combination of paths, where each hidden factor has an associated state and path. This means there are, potentially, as many policies as there are combinations of paths.
</Footnote 2>

<Figure 1>
Parametric depth | Temporal depth | Hierarchical depth | Factorial depth

$P(o_{\tau} | s*{\tau}, a) = Cat(A)$

$P(s_{\tau+1} | s*{\tau}, u_{\tau}, b) = Cat(B)$

$P(u_{\tau+1} | u*{\tau}, c) = Cat(C)$

$P(s_{0} | d) = Cat(D)$

$P(u_{0} | e) = Cat(E)$

$P(A) = Dir(a), \cdots$

$E[P(A)] =: μ(a) = a/a_{0} : a_{0} = \sum_{i}a_{i}$

$E[ln P(A)] =: \varphi(a) = \Psi(α) - \Psi(α_{0})$

$l(a) =: ln(a)$

$\sigma(a) =: μ(e^{a})$

Control Paths & Risk/Ambiguity

$P(u_{\tau+1} | u_{\tau}) = Cat(C) = I : Fixed paths$

$P(u_{\tau+1} | c) = Cat(C) : Control paths$

$C = \pi \odot \sigma(-G)$

$G_{h} = \sum_{g} o_{\tau+1}^{g,h} \odot (l(o*{\tau+1}^{g,h}) - \varphi(c^{g})) - H^{g} \odot s_{\tau+1}^{h}$

$o_{\tau+1}^{g,h} = μ(a^{g}) \odot s*{\tau+1}^{h}$

$s_{\tau+1}^{h} = μ(b \odot \pi*{h}) \odot s_{\tau}$

$H^{g} = 1 \odot (\mu(a^{g}) \circ \varphi(a^{g}))$

<Figure 1 Description>
Figure 1: Generative models. A generative model specifies the joint probability of observable consequences and their hidden causes. Usually, the model is expressed in terms of a likelihood (the probability of consequences given their causes) and priors (over causes). When a prior depends upon a random variable it is called an empirical prior. Here, the likelihood is specified by a tensor A, encoding the probability of an outcome under every combination of states (s). Priors over transitions among hidden states, B depend upon paths (u), whose transition probabilities are encoded in C. Certain (control) paths are more probable a priori if they minimise their expected free energy (G), expressed in terms of risk and ambiguity (white panel). If the path is not controllable, it remains fixed over the epoch in question, where E specifies the prior over paths. The left panel provides the functional form of the generative model in terms of categorical (Cat) distributions that are themselves parameterised as Dirichlet (Dir) distributions, equipping the model with the parametric depth. The lower equalities list the various operators required for variational message-passing in Figure 2. These functions are taken to operate on each column of their tensor arguments. The graph on the lower left depicts the generative model as a probabilistic graphical model that foregrounds the implicit temporal depth implied by priors over state transitions and paths. This example shows dependencies for fixed paths. When equipped with hierarchical depth the POMDP acquires a separation of temporal scales. This follows because higher states generate a sequence of lower states, i.e., the initial state (via the D tensor) and subsequent path (via the E tensor). This means higher levels unfold more slowly than lower levels, furnishing empirical priors that contextualise the dynamics of their children. At each hierarchical level, hidden states and accompanying paths are factored to endow the model with factorial depth. In other words, the model ‘carves nature at its joints’ into factors that interact to generate outcomes (or initial states and paths at lower levels). The implicit context-sensitive contingencies are parameterised by tensors mapping from one level to the next (D and E). Subscripts pertain to time, while superscripts denote distinct factors (f), outcome modalities (g) and combinations of paths over factors (h). Tensors and matrices are denoted by uppercase bold, while posterior expectations are in lowercase bold. The matrix $\pi$ encodes the probability over paths, under each policy (for notational simplicity, we have assumed a single control path). The $\odot$ notation implies a generalised inner (i.e., dot) product or tensor contraction, while $\circ$ denotes the Hadamard (element by element) product. $\Psi()$ is the digamma function, applied to the columns of a tensor.
</Figure 1 Description>

</Figure 1>

The generative model in Figure 1 means that outcomes are generated as follows: first, a policy is selected using a softmax function of expected free energy. Sequences of hidden states are generated using the probability transitions specified by the selected combination of paths (i.e., policy). Finally,these hidden states generate outcomes in one or more modalities. Inference about hidden states (i.e.,state estimation) corresponds to inverting a generative model, given a sequence of outcomes, while learning corresponds to updating model parameters. The requisite expectations constitute the sufficient statistics (s,u,a) of posterior beliefs $Q(s,u,a)=Q_{s}(s)Q_{u}(u)Q_{a}(a)$. The implicit factorisation of this approximate posterior effectively partitions model inversion into inference, planning and learning.

### Variational free energy and inference

In variational Bayesian inference (a.k.a., approximate Bayesian inference), model inversion entails the minimisation of variational free energy with respect to the sufficient statistics of approximate posterior beliefs. This can be expressed as follows, where, for clarity, we will deal with a single factor, such that the policy (i.e., combination of paths) becomes the path, π=u. Omitting dependencies on previous states, we have for model m:

<Equation 1>
$Q(s_{\tau },u_{\tau },a)=\arg \min_{Q}F$

$F=E_{Q}[\ln Q(s_{\tau},u_{\tau},a)-\ln P(o_{\tau}\vert s_{\tau},u_{\tau},a)-\ln P(s_{\tau},u_{\tau},a)]$

$=vD_{KL}[Q(s_{\tau },u_{\tau },a)\vert \vert P(s_{\tau },u_{\tau },a \vert o_{\tau })]-\ln P(o_{\tau })$

$=D_{KL}[Q(s_{\tau },u_{\tau },a)\vert \vert P(s_{\tau },u_{\tau },a)]-E_{Q}[\ln P(o_{\tau }\vert s_{\tau },u_{\tau },a)]$
</Equation 1>

Because the (KL) divergences cannot be less than zero, the penultimate equality means that free energy is zero when the (approximate) posterior is the true posterior. At this point, the free energy becomes the negative log evidence for the generative model (Beal, 2003). This means minimising free energy is equivalent to maximising model evidence.

Planning emerges under active inference by placing priors over (controllable) paths to minimise expected free energy (Friston et al., 2015):

<Equation 2>
$G(u)=E_{Q_{u}}[\ln Q(s_{\tau+1},a\vert u)-\ln Q(s_{\tau+1},a \vert o_{\tau+1},u)-\ln P(o_{\tau+1}\vert c)]$

$=-E_{Q_{u}}[\ln Q(a\vert s_{\tau +1},o_{\tau +1},u)-\ln Q(a\vert s_{\tau +1},u)]- E_{Q_{u}}[\ln Q(s_{\tau+1}\vert o_{\tau+1},u)-\ln Q(s_{\tau+1}\vert u)]-E_{Q_{u}}[\ln P(o_{\tau+1}\vert c)]$

$=-E_{Q_{u}}[D_{KL}[Q(a\vert s_{\tau +1},o_{\tau +1},u)\vert \vert Q(a\vert s_{\tau +1},u)]] + {D_{KL}[Q(o_{\tau +1}\vert u) \vert \vert P(o_{\tau +1}\vert c)]-E_{Q_{u}}[\ln Q(o_{\tau +1}\vert s_{\tau +1},u)]}$
</Equation 2>

Here, $Q_{u}=Q(o_{\tau+1},s_{\tau +1},a\vert u)=P(o_{\tau +1},s_{\tau +1},a\vert u,o_{0},\cdots ,o_{\tau })=P(o_{\tau +1}\vert s_{\tau +1},a)Q(s_{\tau +1},a\vert u)$ is the posterior predictive distribution over parameters, hidden states and outcomes at the next time step,under a particular path. Note that the expectation is over observations in the future that become random variables, hence, expected free energy. This means that preferred outcomes-that subtend expected cost and risk-are prior beliefs,which constrain the implicit planning as inference (Attias, 2003;Botvinick and Toussaint, 2012; Van Dijk and Polani, 2013).

One can also express the prior over the parameters in terms of an expected free energy,where,marginalising over paths:

<Equation 3>
$P(a)=\sigma(-G)$

$G(a)=E_{Q_{a}}[\ln P(s\vert a)-\ln P(s\vert o,a)-\ln P(o\vert c)]$

$=-E_{Q_{a}}[\ln P(s\vert o,a)-\ln P(s\vert a)]-E_{Q_{a}}[\ln P(o\vert c)]$

$=-E_{Q_{a}}[D_{KL}[P(o,s\vert a)\vert \vert P(o\vert a)P(s\vert a)]]-E_{Q_{a}}[\ln P(o\vert c)]$
</Equation 3>

where $Q_{a}=P(o\vert s,a)P(s\vert a)=P(o,s\vert a)$is the joint distribution over outcomes and hidden states,encoded by Dirichlet parameters.Note that the Dirichlet parameters encode the mutual information,in the sense that they implicitly encode the joint distribution over outcomes and their hidden causes.When normalising each column of the a tensor, we recover the likelihood distribution (as in Figure 1).However,we could normalise over every element, to recover a joint distribution [as in Equation(5) later].

Expected free energy can be regarded as a universal objective function that augments mutual information with expected costs or constraints. Constraints-parameterised by c-reflect the fact that we are dealing with open systems with characteristic outcomes, o. This can be read as an expression of the constrained maximum entropy principle (Ramstead et al., 2022). Alternatively, it can be read as a constrained principle of maximum mutual information or minimum redundancy (Ay et al., 2008; Barlow, 1961; Linsker, 1990; Olshausen and Field, 1996). In machine learning, this kind of objective function underwrites disentanglement (Higgins et al., 2021; Sanchez et al., 2019), and generally leads to sparse representations (Gros, 2009; Olshausen and Field, 1996; Sakthivadivel, 2022; Tipping, 2001).

There are many special cases of minimising expected free energy. For example, maximising expected information gain maximises (expected) Bayesian surprise (Itti and Baldi, 2009), in accord with the principles of optimal experimental design (Lindley, 1956). This resolution of uncertainty is related to artificial curiosity (Schmidhuber, 1991; Still and Precup, 2012) and speaks to the value of information (Howard, 1966). Expected complexity or risk is the same quantity minimised in risk sensitive or KL control (Klyubin et al., 2005; van den Broek et al., 2010), and underpins (free energy) formulations of bounded rationality based on complexity costs (Braun et al., 2011; Ortega and Braun, 2013) and related schemes in machine learning; e.g., Bayesian reinforcement learning (Ghavamzadeh et al., 2016). Finally, minimising expected cost subsumes Bayesian decision theory (Berger, 2011).

### 0.1 Active inference

In variational inference and learning, sufficient statistics—encoding posterior expectations—are updated to minimise variational free energy. Figure 2 illustrates these updates in the form of variational message passing (Dauwels, 2007; Friston et al., 2017a; Winn and Bishop, 2005). For example, expectations about hidden states are a softmax function of messages that are linear combinations of other expectations and observations.

<Equation 4>
$s_{\tau }^{f}=\sigma (\mu _{\\uparrow A}^{f}+\mu _{\arrowright B}^{f}+\mu _{\arrowleft B}^{f}+\cdots )$

$\mu _{\uparrow A}^{f}=\sum _{g\in ch(f)}\mu _{\uparrow A}^{g,f}$

$\mu _{\uparrow A}^{g,f}= o_{\tau }^{g} \odot \varphi (a^{g})\odot _{i\in pa(g)\f}s_{\tau }^{i}$
</Equation 4>

Here, the ascending messages from the likelihood factor are a linear mixture <Footnote 3/> of expected states and observations, weighted by (digamma) functions of the Dirichlet counts that correspond to the parameters of the likelihood model (c.f., connection weights). The expressions in Figure 2 are effectively the fixed points (i.e., minima) of variational free energy. This means that message passing corresponds to a fixed-point iteration scheme that inherits the same convergence proofs of coordinate descent (Beal, 2003; Dauwels, 2007; Winn and Bishop, 2005). <Footnote 4/>

<Figure 2>

Message passing on factor graphs
<A section>
$μ_{\uparrow_{A}}^{g,f} = o_{\tau}^{g} \odot \varphi(a^{g}) \odot_{i \in pa(g) \backslash f} s_{\tau}^{i}$

<learning>
$a^{g} \leftarrow a^{g} + 0_{\tau}^{g} \otimes_{i \in pa(g)} s_{\tau}^{i}$
</learning>
</A section>

<B section>
$μ_{\rightarrow B}^{f} = \varphi(b^{f}) \odot s_{\tau-1}^{f} \odot u_{\tau-1}^{f}$

$μ_{\leftarrow B}^{f} = \varphi(b^{fT}) \odot s_{\tau+1}^{f} \odot u_{\tau}^{f}$

$μ_{\uparrow {B}}^{f} = s_{\tau}^{f} \odot \varphi(b^{f}) \odot s_{\tau-1}^{f}$

$μ_{\uparrow {A}}^{f} = \sum_{g \in ch(f)} \mu_{\uparrow {A}}^{g,f}$

$μ_{\uparrow {D}}^{f} = \sum_{d \in ch(f)} \mu_{\uparrow {D}}^{d,f}$

$μ_{\uparrow {E}}^{f} = \sum_{e \in ch(f)} \mu_{\uparrow {E}}^{e,f}$

$s_{0}^{f} = \sigma(\mu_{\uparrow {A}}^{f} + \mu_{\uparrow {D}}^{f} + \mu_{\uparrow {E}}^{f} + \mu_{\downarrow D}^{f})$

$s_{\tau}^{f} = \sigma(\mu_{\uparrow {A}}^{f} + \mu_{\rightarrow B}^{f} + \mu_{\leftarrow B}^{f})$

<learning B>
$b^{f} \leftarrow b^{f} + s_{\tau}^{f} \otimes s_{\tau-1}^{f} \otimes u_{\tau-1}^{f}$
</learning B>

$F_{0}^{f} = s_{0}^{f} \odot (l(s_{0}^{f}) - \mu_{\uparrow {A}}^{f} - \mu_{\uparrow {D}}^{f} - \mu_{\uparrow {E}}^{f} - \mu_{\downarrow D}^{f})$

$F_{\tau}^{f} = s_{\tau}^{f} \odot (l(s_{\tau}^{f}) - \mu_{\rightarrow B}^{f} - \mu_{\leftarrow B}^{f}) - s_{\tau}^{f} \odot \mu_{\uparrow {A}}^{f}$
</B section>

<C section>
$u_{0}^{f} = \sigma(\mu_{\downarrow {E}}^{f} + \mu_{C}^{f})$

$u_{\tau-1}^{f} = \sigma(\mu_{\uparrow {B}}^{f} + \mu {C}^{f})$

$μ_{C}^{f} = l(u_{\tau-2}^{f})$

$μ_{C}^{f} = l(\pi^{f} \odot \sigma(-G))$

<learning C>
$\mathfrak{c}^{g} \leftarrow \mathfrak{c}^{g} + o_{\tau}^{g}$
</learning C>

$F_{0}^{f} = u_{0}^{f} \odot (l(u_{0}^{f}) - \mu_{\downarrow E}^{f})$

$F_{\tau-1}^{f} = u_{\tau-1}^{f} \odot (l(u_{\tau-1}^{f}) - \mu_{\uparrow {B}}^{f} - \mu_{C}^{f})$
</C section>

<D section>
$μ_{\uparrow_{D}}^{d,f} = s_{0}^{d} \odot \varphi(d^{d}) \odot_{i \in pa(d) \backslash f} s_{t}^{i}$

$μ_{\downarrow D}^{f} = \varphi(d^{f}) \odot_{i \in pa(f)} s_{t}^{i}$

<learning D>
$d^{f} \leftarrow d^{f} + s_{0}^{f} \otimes_{i \in pa(f)} s_{t}^{i}$
</learning D>
</D section>

<E section>
$μ_{\uparrow {E}}^{e,f} = u_{0}^{e} \odot \varphi(e^{e}) \odot_{i \in pa(e) \backslash f} s_{t}^{i}$

$μ_{\downarrow E}^{f} = \varphi(e^{f}) \odot_{i \in pa(f)} s_{t}^{i}$

<learning E>
$e^{f} \leftarrow e^{f} + u_{0}^{f} \otimes_{i \in pa(f)} s_{t}^{i}$
</learning E>
</E section>

<Figure 2 Description>
Figure 2:Belief updating and variational message passing: the right panel presents the generative model as a factor graph, where the nodes (square boxes) correspond to the factors of the generative model (labelled with the associated tensors). The edges connect factors that share dependencies on random variables.The leaves of (filled circles) correspond to known variables, such as observations ($o$). This representation is useful because it scaffolds the message passing-over the edges of the factor graph-that underwrite inference and planning. The functional forms of these messages are shown in the left-hand panels. For example, the expected path - in the first equality of <section C/> - is a softmax function of two messages. The first is a descending message $\mu _{\downarrow E}^{f}$ from $E$ that inherits from expectations about hidden states at the level above. The second is the log-likelihood of the path based upon expected free energy, $G$. This message depends upon Dirichlet counts scoring preferred outcomes-i.e., prior constraints on modality g-encoded in $c^{g}$: see Figure 1 and Equation (2). The two expressions for $\mu_{C}^f$ correspond to fixed and control paths, respectively. The updates in the lighter panels correspond to learning;i.e.,updating Bayesian beliefs about parameters. Similar functional forms for the remaining messages can be derived by direct calculation. The $\odot$ notation implies a generalised inner product or tensor contraction, while $\otimes$ denotes an outer product. ch(·) and pa(·)return the children and parents of latent variables.
</Figure 2 Description>
</Figure 2>

<Footnote 3> The notation implies a sum product operator; i.e., the dot or inner product that sums over one dimension of a numeric array or tensor. In this paper, these sum product operators are applied to a vector $a$ and a tensor $A$ where,$a \odot A$ implies the sum of products is taken over the leading dimension, while $A \odot a$ implies the sum is taken over a trailing dimension. For example, $1 \odot A$ is the sum over rows and $A \odot 1$ is the sum over columns, where $1$ is a vector of ones and $A$ is a matrix. This notation replaces the Einstein summation notation to avoid visual clutter. <Footnote 3/>

<Footnote 4> Figure 2 and Equation 4 provide both the forward and backward messages in time, characteristic of forward-backward (i.e., Bayesian smoothing) schemes. In practice - and in the examples below - it is sometimes simpler to omit backward messages; in which case the forward messages can be replaced with exact updates. </Footnote 4>

### 0.2 Active learning

Active learning has a specific meaning in this paper. It implies that the updating of Dirichlet counts depends on expected free energy; namely,the mutual information encoded by the tensors:see Equation (1). This means that an update is selected in proportion to the expected information gain. Consider two actions: to update or not to update. From Figure 2, we have (dropping the modality superscript for clarity):

<Equation 5>
$\Delta a = o_{\tau}\otimes_{i\in pa} s_{\tau}^{i}$

EL$P(o,s\vert a)]=\overline {a}=:\frac {a}{\sum (a)}$

$E_{Q}[a\vert u=u_{o}]=a\vert u_{o}=a$

$E_{Q}[a\vert u=u_{1}]=a\vert u_{1}=a+\Delta a$
</Equation 5>

Here,$\sum (a)=:1\odot a\odot _{i\in pa}1$is the sum of all tensor elements. The prior probability of committing to an update is given by the expected free energy of the respective Dirichlet parameters, which scores the expected information gain (i.e., mutual information) and cost <Footnote 5/>:

<Equation 6>
$P(u)=\sigma (-\alpha⋅G(a|u))$

$G(a)=-E_{Q_{a}}[D_{KL}[Q(s,o\vert a)\vert \vert Q(s\vert a)P(o\vert a)]-E_{Q_{a}}[\ln P(o\vert c)]]$

$=(1 \odot \overline {a})\odot l(1 \odot \overline {a})+(\overline {a} \odot 1)\odot l(\overline {a} \odot 1)-1\odot (\overline {a}\times l(\overline {a}))\odot 1-\varphi (c)\odot (\overline {a} \odot 1)$
</Equation 6>

This prior over the updates furnishes a Bayesian model average of the likelihood parameters,effectively marginalising over update policies:

<Equation 7>
$E_{Q}[a_{\tau +1}^{g}]=P(u_{0})$ $.E_{Q}_{Q}[a_{\tau }^{g}\vert u=u_{o}]+P(u_{1})E_{Q}[a_{\tau }^{g}\vert u=u_{i}]$

$\rightarrow $

$a_{\tau +1}^{g}=P(u_{0})\cdot a_{\tau }^{g}+P(u_{1})(a_{\tau }^{g}+\Delta a_{\tau }^{g})$

$=a_{\tau}^{g}+P(u_{1})\Delta a_{\tau }^{g}$
</Equation 7>

<Footnote 5> For simplicity, we assume tensors have been formatted as matrices,by vectorising the second andtrailing dimensions. </Footnote 5>

In equation (6), $\alpha$ plays the role of a hyperprior that determines the sensitivity to expected free energy.When this precision parameter is large, the Bayesian model average above becomes Bayesian model selection; i.e., either the update is selected, or it is not.

This kind of active learning rests on treating an update as an action that is licensed if expected free energy decreases. A complementary perspective—on this selective updating—is that it instantiates a kind of Maxwell’s Demon; selecting just those updates that maximise (constrained) mutual information. Exactly the same idea can be applied to model selection, leading to active selection.

### 0.3 Active selection

In contrast to learning—that optimises posteriors over parameters—Bayesian model selection or structure learning (Tenenbaum et al., 2011; Tervo et al., 2016; Tomasello, 2016) can be framed as optimising the priors over model parameters. On this view, model selection can be implemented efficiently using Bayesian model reduction, which starts with an expressive model and removes redundant parameters. Crucially, Bayesian model reduction can be applied to posterior beliefs after the data have been assimilated. In other words, Bayesian model reduction is a post hoc optimisation that refines current beliefs based upon alternative models that may provide potentially simpler explanations (Friston and Penny, 2011).

Bayesian model reduction is a generalisation of ubiquitous procedures in statistics (Savage, 1954). In the present setting, it reduces to something remarkably simple: by applying Bayes rules to parent and reduced models it is straightforward to show that the change in variational free energy can be expressed in terms of posterior Dirichlet counts **a**, prior counts a and the prior counts that define a reduced model a’. Using  to denote the beta function, we have (Friston et al., 2018):

<Equation 8>
$\Delta F=\ln P(o\vert a)-\ln P(o\vert a^{\prime })$

$=\ln B(**a**)+\ln B(a^{\prime })-\ln B(a)-\ln B(**a**+a^{\prime }-a)$

$**a^{\prime }**=**a**+a^{\prime }-a$
</Equation 8>

Here, **a’** corresponds to the posterior that one would have obtained under the reduced priors. Please see (Friston et al., 2020; Smith et al., 2020), for worked examples in epidemiology and neuroscience,respectively.

The alternative to Bayesian model reduction is the bottom-up growth of models to accommodate new data or content. If one considers the selection of one (parent) model over another (augmented) model as an action, then the difference in expected free energy furnishes a log prior over models that can be combined with the (variational free energy bound on) log marginal likelihoods to score their posterior

probability. This can be expressed in terms of a log Bayes factor (i.e., odds ratio) comparing the likelihood of two models, given some observation, o:

<Equation 9>
$\ln \frac {P(m\vert o)}{P(m^{\prime }\vert o)}=\ln \frac {P(o\vert m)P(m)}{P(o\vert m^{\prime })P(m^{\prime })}=\Delta F+\Delta G$

$\Delta F=\ln P(o\vert m)-\ln P(o\vert m^{\prime })$

$\Delta G=\ln P(m)-\ln P(m^{\prime })=G(**a**\vert m)-G(**a^{\prime }**\vert m^{\prime })$
</Equation 9>

Here, **a** and **a’** denote the posterior expectations of parameters under a parent m, and augmented model m’, respectively. The difference in expected free energy reflects the information gain in selecting one model over the other, following Equation 6. One can now retain or reject the parent model, depending upon whether the log odds ratio is greater than or less than zero, respectively. Active model selection therefore finds structures with precise or unambiguous likelihood mappings. When assimilating new (e.g., training) data one can simply equip the model with a new latent cause to explain each (unique) observation when, and only when, expected free energy decreases (Friston et al., 2023b). This affords a fast kind of structure learning. Before illustrating the above procedures, we now consider a particular structural form that characterises the generative models, used in the illustrative applications.

### 0.4 Renormalising generative models

Renormalisability is feasible under the models in Figure 1. This follows because the dynamics constitute a coordinate descent on variational free energy, leading to paths of least action; namely, a path integral of variational free energy (Friston et al., 2023a). However, we also require renormalising transformations of model parameters from one hierarchical level to the next. These scale transformations entail a coarse graining that generally induce a separation of temporal scales; such that the dynamics—here, belief updating—slow down, as one ascends levels or scales. The implicit RG-flow rests upon the inclusion of dynamics in the generative model.

In discrete time, the inclusion of paths means that a succession of states at any given level can be generated by specifying the initial state and successive transitions, encoded by the slice of the transition tensor specified by a path. Crucially, the initial state and path can be generated from the superordinate state, which has its own dynamics and associated path. This structure can be read in a number of ways. It can be regarded as a discrete version of switching dynamical systems (Linderman et al., 2016; Olier et al., 2013), in which the switching variables (i.e., paths) change at a slower timescale than the dynamics or paths at the scale being switched. In the limit of continuous time, the composition of implicit RG operators means that one can model changes or switches in velocity—i.e., acceleration— and, at the next level, changes in acceleration—i.e., jerk, and so on. In continuous state-space models,this reduces to working in generalised coordinates of motion (Friston et al., 2010; Kerr and Graham,2000).

A more intuitive view—of the latitude afforded by temporal renormalisation—is that successively higher levels encode sequences of sequences and, implicitly, compositions of events or episodes. In other words, at a deep level, one state can generate sequences of sequences of sequences; thereby,destroying the Markovian properties of content generated at the lowest level. It is this deep structure that has been leveraged in applications of active inference under continuous models of song and speech;e.g., (Friston and Kiebel, 2009; Yildiz et al., 2013). We will see the discrete homologues of the ensuing semi-Markovian processes later.

In addition to the renormalisation over time, we also have to consider renormalisation over state-space. The example in Figure 3 illustrates a graphical model in which groups of states at a lower level are generated by a single state at the higher level. In the next section, we will associate states at the lowest level with the value of pixels and successive block transformations (i.e., tessellations) with image compression. An important aspect of these models is that the states at any level never share children in the lower level. This renders latent factors at every level conditionally independent. Conditional independence follows from the fact that the Markov blanket of any given state comprises its parents, children and parents of children; however, its children have no co-parents, rendering hidden factors D-separated, when conditioned upon the initial states (and paths) of the level below. In turn, this has the practical implication that the likelihood mappings that link different levels or scales (i.e., the D and E tensors in Figure 2) are low dimensional matrices at every level of the hierarchy.

<Figure 3>
Renormalising Generative model

![](https://web-api.textin.com/ocr_image/external/ed28901b1582e8ee.jpg)

Likelihoods or empirical priors: $A^{n}=\{D_{1}^{n},E_{1}^{n},D_{2}^{n},E_{2}^{n},\cdots \}$

Dynamics or transition priors: $B^{n}=\{B_{1}^{n},B_{2}^{n},\cdots \}$

Figure 3: Renormalising generative model. This graphical model illustrates the architecture of renormalising generative models (temporal renormalisation has been omitted for clarity). In these models, the latent states at any given level generate the initial conditions and paths of [groups of] states at the lower level (red box). This means that the trajectory over a finite number of timesteps at the lower level is generated by a higher state. This entails a separation of temporal scales and implicit renormalisation, such that higher states only change after a fixed number of lower state transitions. This kind of model can be specified in terms of (i) transition tensors (B) at each level, encoding transitions under each discrete path and (ii) likelihood mappings between levels, corresponding to the D and E tensors of previous figures. These can be treated as subtensors of likelihood mappings $A^{n}=\{D_{1}^{n},E_{1}^{n},D_{2}^{n},E_{2}^{n},\cdots \}$ that furnish empirical priors over the states (and paths) at each level (n). Because each state (and path) has only one parent, the ensuing Markov blanket (blue circles) of each state (red circle) ensures conditional independence among latent factors. In sum, a renormalising generative model (RGM) is a hypergraph, parameterised by two sorts of (A and B) tensors, in which the children of states at any level bipartition into initial states and paths. In this example, the blocking transformation groups pairs of states (and paths).
</ Figure 3>

Models of this sort can be regarded as generating local dependencies within each group of states at the lower level, where global (between-group) dependencies are modelled at higher levels. They feature a characteristic progression from local to global as one ascends the hierarchy: c.f., (Hochstein and Ahissar, 2002), providing an efficient way to model data that show strong local dependencies over space and time <Reference Footnote 6/>.

In the setting of discrete models, one can also regard an RGM as an expressive way of modelling nonlinearities in the generation of data; much in the spirit of deep neural networks with nonlinear activation or rectification functions. In the limit of precise likelihood mappings, this can be viewed as the composition of logical operators. For example, if the first two elements of the leading dimension of a D likelihood tensor were nonzero, this means that the parent state can generate the first OR second child’s initial state. Conversely, nonzero elements of two likelihood tensors generate a particular state of one child AND another child. Heuristically, one can see why an RGM can compose operators to represent or generate content that has compositional structure. The inversion of an RGM could be construed as a simple form of abductive (e.g., modal) logic. In the ensuing example, this perspective is leveraged to learn the composition of local image features subtending global objects.

<Footnote 6> A more thorough treatment of the implicit RG operator or blocking transformation would rest on characterising conditional independencies within and between groups, in terms of their Markov blankets Friston, K.J.,Fagerholm, E.D., Zarghami, T.S., Parr, T., Hipólito, I., Magrou, L., Razi, A., 2021c. Parcels and particles: Markov blankets in the brain. Network Neuroscience 5, 211-251. However, for systems with strictly local conditional dependencies (e.g., Markov random Fields) the Markov blanket of any element constitutes its nearest neighbours. This motivates the use of the spin-block transformations: e.g., Kaluza, P., Meyer-Ortmanns, H., 2010. On the role of frustration in excitable systems. Chaos 20, 043111, Vidal, G., 2007. Entanglement renormalization. Physical Review Letters 99.</Footnote 6>

## 1. Image Compression and Compositionality

We start with the simplest example of renormalising generative models apt for image classification and recognition. The aim here is to automatically assemble an RGM to classify and generate the image content to which it is exposed. In other words, we seek procedures for automatic structure learning—followed by learning the parameters of the ensuing structure—which can then be deployed to classify or generate the kind of content on which it was trained.

The first step is to quantise continuous pixel values for an image of any given size. Effectively, this involves mapping continuous pixel values to some discrete state space, whose structure can be learned automatically by recursive applications of a blocking transformation. In this example, we group together local pixels by tiling (i.e., tessellating) an image, partitioning it into little squares with a spin-block transformation (Vidal, 2007) <Reference Footnote 7/>. Each group is then subject to singular value decomposition, given a training set of images, to identify an orthogonal (spatial) basis set of singular vectors. This grouping is followed by a reduction operator that by retaining singular variates with large singular values (here, the first 32 principal vectors based upon groups of 4x4 pixels). Under linear transformations, this is guaranteed to maximise the mutual information in accord with Equation (3) (given the absence of prior constraints). One way to see this is to assume a precise conditional distribution of a continuous variable I given observations that can be expressed in terms of linear weights inside a Dirac delta, and identify the weights that maximise the mutual information (using ρ to indicate a mean-centred sample distribution):
<Equation 10>
$p(I\vert o)=\delta (o-W.I)\Rightarrow D_{KL}[\rho (I)p(o\vert I)\vert \vert \rho (I)\rho (o)]$

$=-E_{\rho (o)}[\ln \rho (o)]\approx \frac {1}{2}\ln \vert (W^{T}US)^{2}\vert$

$\Rightarrow U\alpha \arg \max _{W}\vert (W^{T}US)^{2}\vert$ (10)

$E_{\rho (o)}[I\odot I^{T}]=US^{2}U^{T},$ $[I_{1},I_{2},\cdots ]=USV^{T}$
</Equation 10>
The conditional entropy of the delta distribution tends to zero and is therefore omitted on the second line. The approximate equality rests upon an assumption that the sample distribution for o is approximately Gaussian and makes use of a singular value decomposition of the concatenated samples, where the diagonal elements of S are singular values. To maximise the entropy of the marginal of o, the weights must be chosen to be proportional to the left singular vectors (columns of U) or, equivalently, the eigenvectors of the sample covariance.

The set of singular variates for each group specifies the pattern for any given image at the corresponding location. The continuous variates then be quantised to a discrete number of levels (here, seven) to provide a discrete representation of each block. This corresponds to the first RG operator (a.k.a., blocking transformation). Given a partition of the image into quantised blocks, we now apply a second block transformation into groups of four nearest neighbours. This reduces the number of blocks by a factor of two in each image dimension. One then repeats this procedure until there is only one group at the highest level or scale.

Each application of the block transformation creates a likelihood mapping (D) from the states at a higher level to the lower level. In other words, the state of a latent factor at any level generates the states of a group at lower levels (or quantised singular variates for pixels within a group at the image level). The requisite likelihood matrices can be assembled using a fast form of structure learning based upon Equation (9). This equation says that the likelihood mapping (in the absence of any constraints) should have the maximum mutual information. This is assured if each successive column of the likelihood matrix is unique. In turn, this means we can automatically assemble the requisite likelihood mappings by appending unique instances of quantised singular variates (encoded as one-hot vectors) in a set of training images. This results in one-hot likelihood arrays for each group that share the same parent at the higher level:
<equation 11>
$A^{(l) }=D_{1}^{(l) }$

$A^{(l-1)}=\{\tilde {D_{1}^{(l-1)},D_{2}^{(l-1)},D_{3}^{(l-1)},D_{4}^{(l-1)}\}$

$A^{n+1}=\{\tilde {D_{1}^{n+1},D_{2}^{n+1},D_{3}^{n+1},D_{4}^{n+1},D_{5}^{n+1},},D_{6}^{n+1}, D_{7}^{n+1}, D_{8}^{n+1},...\}$

$A^{n}=\{\tilde {D_{1}^{n},D_{2}^{n},D_{3}^{n},D_{4}^{n},D_{5}^{n},},D_{6}^{n}, D_{7}^{n}, D_{8}^{n}, D_{9}^{n},D_{10}^{n},D_{11}^{n},D_{12}^{n},D_{13}^{n},},D_{14}^{n}, D_{15}^{n}, D_{16}^{n}...\}$
</equation 11>

We have dropped $E^{n}=[1,1,\cdots ]$ because there is only one path in the absence of dynamics. In this case, the penultimate level comprises the likelihood mappings that generate each quadrant of the image in terms of quadrants of quadrants, much like a discrete wavelet decomposition. The ultimate level corresponds to priors over the (initial) states or class of image. In short, structure learning emerges from the recursive application of blocking transformations of some training images. This is a special case of fast structure learning (see Algorithm 1), described in detail in the next section

At first glance, this procedure may appear to generate likelihood mappings (D matrices) of increasing size, because the combinatorics of increasingly large groups could explode at higher levels. However,by training on a small number of images, one upper bounds the number of states at each level. This follows from the fact that there can be no more columns of the likelihood matrix than there are unique images in the training set. In other words, one can effectively encode a finite number of images—without any loss of information—such that RGM inversion corresponds to lossless compression.

To generalise to a more expansive training set, one can populate the likelihood mappings with small concentration parameters and use active learning to recover an optimal lossy compression. Active learning—according to Equation (7)—simply means accumulating appropriate Dirichlet counts in the likelihood mappings until the mutual information converges to its maximum. This offers a principled way to terminate the ingestion of training data; after which, there can be no further improvement in expected free energy or mutual information.

<Footnote 7> In practice, we use overlapping groups, where the singular value decomposition is applied following weighting by a radial (Gaussian) basis function whose standard deviation is the distance between group centres. </Footnote 7>

### 1.1 A worked example

To demonstrate the above methods, they were applied to the MNIST digit classification problem (LeCun and Cortes, 2005). MNIST images <Reference Footnote 8/> were pre-processed by up-sampling to 32×32 pixels, smoothing and histogram equalisation. In addition, they were converted into a format suitable for video processing with three (TrueColor, RGB) channels. An exemplar image is shown in Figure 4 (left panel).The blocking transformation to discrete state-space is illustrated in the right panel, which shows the reconstructed image (i.e., local mixtures of singular vectors weighted by discrete singular variates). The centroids of each group are shown with small red dots, where each group comprised pixels within a radius of four pixels.

Based upon the prior that there can be a dozen ways of writing any given number, the first 13 (Baker’s dozen) images of each digit class were used for fast structure learning. This produced an RGM with four levels. The centroids of the ensuing groups—of increasing size—are shown as the successively larger red dots in Figure 4. At the penultimate level, this grouping is into quadrants. In this application we equipped the last level—covering all pixel locations—with a likelihood mapping between the known digit class ( i.e., label) and compressed representations at the penultimate level.

The likelihood mappings are shown in Figure 5 to illustrate the ensuing structure. The lower row shows concatenated likelihood mappings at each level. The upper row reproduces these mappings after transposing, to illustrate how states at one level generate the states of groups at the subordinate level. For example, in one image quadrant at level 1, we have 16 groups of 4x4 pixels, whose states are generated by four groups at level 2. Similarly, the four groups at level 2 are generated by one group at a level 3. Level 4 implements our prior knowledge about digit classes, effectively providing a mapping from digit class to the (13×10) exemplar images that have been compressed in a lossless fashion.

<MNIST image />
<MNIST image Locations at scale 1 to 3 />

Figure 4: quantising images. The left panel shows an example of an MNIST image after resizing to 32×32 pixels, following histogram equalisation. The image in the right panel corresponds to the image in pixel space generated by quantised singular variates, used to form a linear mixture of singular vectors over groups of pixels. The centres of the (4x4) groups of pixels are indicated by the small red dots (encircled in white). In this example, the singular variates could take seven discrete values—centred on zero—for a maximum of 16 singular vectors. At subsequentlevels,(2x2) groups of groups are combined via grouping or blocking operators. The centroids of these groups (of groups) at the three successive scales are shown with successively larger red dots. At the third scale,there are four groups corresponding to the quadrants of the original image.

<Footnote 8> The digits were downloaded from https://lucidar.me/en/matlab/load-mnist-database-of-handwritten-digits-in-matlab/ and pre-processed by smoothing with Gaussian convolution kernel (of two pixels width).< Footnote 8/>

<Figure 5>
$A^{n}=\{D_{1}^{n},E_{1}^{n},D_{2}^{n},E_{2}^{n},\cdots \}$

![](https://web-api.textin.com/ocr_image/external/23fa2c67f5cd732f.jpg)

<!-- Level 1 Level 2 Level 3 Level 4 2000 100 500 200 50 4000 300 6000 1000 400 100 500 0 500 1000 nz=87360 200 400 50 100 0 10 mz=4160 nz=1040 nz=130  -->

![](https://web-api.textin.com/ocr_image/external/a1a7617701bc0a7e.jpg)

![](https://web-api.textin.com/ocr_image/external/4771a8c9b03ac304.jpg)

![](https://web-api.textin.com/ocr_image/external/1feff6c2fc06c1f8.jpg)

![](https://web-api.textin.com/ocr_image/external/4445689433684aed.jpg)

![](https://web-api.textin.com/ocr_image/external/e039d568b8daa7f2.jpg)

Figure 5: Renormalising likelihoods. This figure is a schematic representation of the composite likelihood mappings (comprising D and E) among the levels of an RGM,following fast structure learning.By the third level,each latent state can generate an entire image via recursive application of sparse, block diagonal matrices, where 'nz'counts the number of non-zero elements. In this example, the model has been equipped with a fourth level,mapping from 10 digit classes to 130 latent states at the third level (encoding 13 images of 10 digits). These likelihood mappings (that mediate empirical priors) are assembled automatically during structure learning by accumulating unique combinations of (recursively grouped) states at subordinate levels.The upper row reproduces the matrices of the lower row-after transposition-to illustrate the dimension reduction inherent in the grouping of states. For example, the thousand or so states at the second level generate over 6000 states at the first,which specify the mixture of singular vectors required to generate an image. Similarly, the 500 or so states at level 3generate empirical priors over a partition of level 2 states into four subsets or groups (the first is highlighted in cyan),and so on. Crucially,by construction, the children of states at any level constitute a partition, such that every child is included in exactly one subset. This means that states at any level have only one parent,rendering the subsets of the partition at the higher level conditionally independent. In other words, there are no conditionally dependent co-parents. This enables efficient sum-product operations, during model inversion, because one only has to compute dot products of subtensors (i.e., small matrices) specified by the parents of a group.Note that the matrices in this figure are not simple likelihood mappings: they are concatenated likelihood mappings from all hidden states at one level to all hidden states (and paths) at the subordinate level, where the sum to one constraint is applied to the states (or paths) each child could be in.

<Figure 5/>

Note that the graphics in Figure 5 represent concatenated likelihood matrices. In other words,each block of the likelihood matrices generates multiple outcomes; namely, combinations of outputs for several groups. This illustrative concatenation conceals the fact that each likelihood (i.e.,A,D or E tensor) is a relatively small matrix. The implicit sparsity of these likelihoods inherits from the blocking transformations based upon a partition at each level. If we had imposed the additional constraint (i.e., structural prior) that these likelihood mappings are conserved identically over groups, then one would have the discrete homologue of a convolutional neural network, with an implicit weight sharing. Here, we did not impose this prior constraint because different groups of pixels show systematic, location-dependent differences. From a biomimetic perspective, this can be likened to differences in the size of receptive fields between central (i.e., foveal) and peripheral visual fields that speaks to the principles of maximum mutual information and minimum redundancy (Barlow, 1961; Linsker, 1990; Olshausen and Field, 1996; Simoncelli and Olshausen, 2001). Technically, this is reflected in the fact that the peripheral groups of pixels showed little or no variation over exemplar images. This means that only a small number of singular variates were retained in the periphery—explaining why the size of the groups at the first level increases towards the centre of the image (see the lower left panel of Figure 5).

Pursuing the biomimetic theme, Figure 6 illustrates the encoding of images at successively deeper levels of the RGM. The top row (Scale 4) shows the images generated under the first eight levels of the corresponding latent factor. By construction, this factor has 10 levels, corresponding to prior knowledge about the class of each digit. The subsequent rows illustrate the projective fields of particular states at lower levels. These fields can be regarded as the changes in predicted stimuli due to changes in the representations (i.e., the complement of receptive fields). In Figure 6, the first state of every factor of every level was selected to provide a baseline image. This was then subtracted from the image generated by subsequent states of the first factor. The purpose of these characterisations was to show that changing posterior expectations at the highest levels (Scale 3 and 4) produces changes everywhere in the image. In other words, these are coarse-grained global representations of the object represented. Conversely, at subordinate levels (Scale 1 and 2) the projective fields are restricted to local parts of the image. The form of these projective fields is remarkably similar to that seen in the visual system; namely, compact simple receptive fields in early visual cortex and complex fields (e.g., with a centre-surround structure) of greater spatial extent at higher levels in the visual hierarchy (Angelucci and Bullier, 2003; Zeki and Shipp, 1988). It is noteworthy that this kind of functional specialisation is an emergent property of a renormalising generative model.

<4 rows of images depicting the projective fields of each layer/>

![](https://web-api.textin.com/ocr_image/external/ee36b32579ea26a7.jpg)

Figure 6: Renormalisation and projective fields. This figure shows exemplar projective fields of the (MNIST) RGM in terms of posterior predictive densities in pixel space associated with states at successive levels (or scales) in the generative model. The top row corresponds to the posterior predictions of the first eight states at the fourth level, while subsequent rows show the differences in posterior predictions obtained by switching the first state for the subsequent eight states at each level. The key thing to note is that the size of the projective fields become progressively smaller and more localised, as we descend scales or levels.

From a statistical or Gestalt perspective, the progressive enlargement of projective fields can also be viewed in terms of composition and the transformation from local—place coded—representations to global—object centred—representations: e.g., (Hochstein and Ahissar, 2002; Kersten et al., 2004). This is again reminiscent of biomimetic architectures in the sense that elemental image features are encoded at the lower levels of a visual hierarchy while objects and classes (e.g. faces) are encoded at much higher levels with successive levels composing more extended but compressed representations from lower level representations (Alpers and Gerdes, 2007; Kersten et al., 2004; Zeki and Shipp, 1988).

The foregoing illustrates the generation of content following structure learning of a lossless sort. We now turn to inference and classification. This rests upon optimising the parameters of the RGM structure to maximise the marginal likelihood of some training data. Figure 5 illustrates the results of this active learning during exposure to the first 10,000 training images of the MNIST dataset. This training proceeded by (i) populating all the likelihood mappings with small concentration parameters9 and (ii)equipping the highest level of the model with precise priors $(D^{4})$, corresponding to the class labels and Adding a concentration parameter of 1/16 to the one-hot likelihood arrays produced by fast structure learning and renormalising. (iii) accumulating Dirichlet parameters according to Equation (7), with α=512.

This kind of evidence accumulation converges when the expected free energy asymptotes. This convergence is illustrated in the middle panel of Figure 7, which plots the mutual information at the final level as a function of training exemplars. The broken red line corresponds to the upper bound on mutual information afforded by the fact that there are 10 classes or hidden states at the final level. The left panel shows the equivalent (summed) mutual information of lower level likelihood mappings, while the right panel shows the accompanying variational free energy following each exemplar. One can see that there is an initial period of fast learning that asymptotes in terms of mutual information and (negative) variational free energy with little further improvement after about 5,000 samples. Note that the expected free energy provides a convergence criterion that quantifies the number of training exemplars required to maximise model evidence (on average).

![](https://web-api.textin.com/ocr_image/external/68ac0f23c37de04b.jpg)

![](https://web-api.textin.com/ocr_image/external/c0b9d1e1660ec89c.jpg)

![](https://web-api.textin.com/ocr_image/external/2cebbed1a8bad9d0.jpg)

Figure 7: Active learning. This figure reports the assimilation or active learning of the training MNIST dataset. In this example, images were assimilated if, and only if, they increase the expected free energy of the RGM. In the absence of prior preferences or constraints, this ensures minimum information loss by underwriting informative likelihood mappings at each level (i.e., maximising mutual information). The left panels report the mutual information as a function of ingesting 10,000 training images. The left panel reports the mutual information at the first level (blue line) and intermediate levels. The middle panel reports the mutual information at the final (fourth) level. The dashed lines correspond to the maximum mutual information that could be encoded by the likelihood mappings. The right panel shows the corresponding evidence lower bound (negative variational free energy), scored by inferring the latent states (digit class) generating each image. The fluctuations here reflect the fact that some images are more easily explained than others, under this model. As the model improves, there are progressively fewer images with a very low ELBO: i.e., –16 natural units or less.

Figure 8 reports the capacity of the ensuing model to correctly infer or classify the class of each the subsequent 1000 (unseen test) images. This figure provides a nuanced report of classification performance, which reflects the fact that we have two kinds of inference at hand. These rest on (i) the posterior distribution over digit classes and (ii) the marginal likelihood that the image is classifiable under the model. This means that one can assess the accuracy of classification conditioned upon whether a particular image was classifiable; enabling a more comprehensive characterisation of performance in terms of sensitivity and specificity. The format adopted in Figure 8 plots the classification accuracy as a function of the ELBO (right panel) and the distribution of ELBOs for correctly and incorrectly classified images (left panel). The thing to note here is that classification accuracy increases with the marginal likelihood that each image belongs to the class of numbers. For example, if we split the test data into two halves, the half with the highest marginal likelihood was classified with 99.8% accuracy, while the classification accuracy for the entire test set was only 95.1%

Correct and incorrect classification

![](https://web-api.textin.com/ocr_image/external/161309e3bd67fc5d.jpg)

![](https://web-api.textin.com/ocr_image/external/b469a38217691002.jpg)

Figure 8: Classification and confidence. This figure reports classification performance following the learning described Figure 7. Because inverting a generative model corresponds to inference, recognition or classification, one can evaluate the posterior over latent causes—here, digit class—and the marginal likelihood (i.e., model evidence) of an image, while accommodating uncertainty about its class. This means that one can score the probability that each image was caused by any digit class in terms of the ELBO. The distribution of the ELBO over the 10,000 training images is shown as a histogram in the left panel (for correctly classified images). The smaller histogram (foregrounded) shows the distribution of log-likelihoods for the subset of images that were classified incorrectly. Having access to the marginal likelihood means that one can express classification accuracy as a function of the (marginal) likelihood the image was generated by a digit. The ensuing classification accuracy is shown in the right panel as a function of a threshold (c.f., Occam's window) on the ELBO or evidence that each image was generated by a digit. The vertical dashed lines show the median ELBO (-13.85 nats). Classification accuracy for all images was only 95.1%. However, the accuracy rises to 99.8% following a median split based on their marginal likelihoods.

Images with a low marginal likelihood can be regarded as ambiguous or difficult to classify because they have a small likelihood of being sampled from the class of digits. Figure 9 provides some examples,which speak to the potential importance of scoring the validity of classification (Bach et al., 2015).

<!-- Label : 9Classification : 5Label : 2Classification : 5Label : 5Classification : 3Label : 3Classification : 2 Label : 8Classification : 3Label : 9Classification : 5Label : 3Classification : 8Label : 3Classification : 2  -->

![](https://web-api.textin.com/ocr_image/external/feb9c748a6d859b6.jpg)

Figure 9: classification failures. This figure provides examples of incorrect classification of images with a small marginal likelihood. Each pair of images presents the training image with its label and the corresponding posterior prediction in pixel space and accompanying maximum a posteriori classification.

### Summary

This section illustrates the use of renormalisation procedures for learning the structure of a generative model for object recognition—and generation—in pixel space. The protocol uses a small number of exemplar images to learn a renormalising structure apt for lossless compression. The ensuing structure was then generalised by active learning; i.e., learning the likelihood mappings that parameterise the block transformations required to compress images sampled from a larger cohort. This active learning ensures a high mutual information between the scale-invariant mapping from pixels to objects or digit classes. Finally, the RGM was used to classify test images by inferring the most likely digit class.

It is interesting to compare this approach to learning and recognition with the complementary schemes in machine learning. First, the supervision in active inference rests on supplying a generative model with prior beliefs about the causes of content. This contrasts with the use of class labels in some objective function for learning. In active inference, the objective function is a variational bound on the log evidence or marginal likelihood. Committing to this kind of (universal) objective function enables one to infer the most likely cause (e.g., digit class) of any content and whether it was generated by any cause (e.g., digit class), per se.

In classification problems of this sort, test accuracy is generally used to score how well a generative model or classification scheme performs. This is similar to the use of cross-validation accuracy based upon a predictive posterior. The key intuition here is that test and cross-validation accuracy can be read as proxies for model evidence (MacKay, 2003). This follows because log evidence corresponds to accuracy minus complexity: see Equation (2). However, when we apply the posterior predictive density to evaluate the expected log likelihood of test data, the complexity term vanishes, because there is no further updating of model parameters. This means, on average, the log evidence and test or cross-validation accuracy are equivalent (provided the training and test data are sampled from the same distribution). Turning this on its head, models with the highest evidence generalise, in the sense that they furnish the highest predictive validity or cross validation (i.e., test) accuracy. One might argue that

the only difference between variational procedures and conventional machine learning is that variational procedures evaluate the ELBO explicitly (under the assumed functional form for the posteriors),whereas generic machine learning uses a series of devices to preclude overfitting; e.g., regularisation,mini-batching, and other stochastic schemes. See (Sengupta and Friston, 2018) for further discussion.

This speaks to the sample efficiency of variational approaches that elude batching and stochastic procedures. For example, the variational procedures above attained state-of-the-art classification accuracy on a self-selected subset of test data after seeing 10,000 training images. Each training image was seen once, with continual learning (and no notion of batching). Furthermore, the number of training images actually used for learning was substantially smalle$r^{10}$than 10,000; because active learning admits only those informative images that reduce expected free energy. This (Maxwell’s Demon) aspect of selecting the right kind of data for learning will be a recurrent theme in subsequent sections.

Finally, the requisite generative model was self-specifying, given some exemplar data. In other words,the hierarchical depth and size of the requisite tensors were learned automatically within a few seconds on a personal computer. In the next section, we pursue the notion of efficiency and compression in the context of timeseries and state-space generative models that are renormalised over time.

## 2. Video compression and generative AI

This section generalises the renormalising procedures of the previous section to include dynamics for recognising and generating ordered sequences of images. Procedurally, this simply involves specifying a scale transformation in time, and installing unique state transitions into the prior transition tensors at each level of the RGM. In this setting, structure learning reduces to quantising images in space, colour and time to produce time-colour-pixel voxels. Unique transitions among neighbouring voxels are then recorded in B tensors; where each unique voxel state is recorded in the column the corresponding A matrix of each group of voxels. The timeseries of quantised images is then partitioned into segments of equal lengths (e.g., pairs) and the ensuing segments are inverted (using the A and B tensors) to evaluate posterior estimates over the initial state and path, of each segment11. This produces a new sequence that is coarse-grained in time. Neighbouring states (and paths) are then grouped together and the process is repeated to populate the likelihood mappings (D and E) from parents at the higher level. By repeating this process, one ends up with a representation of an image sequence in terms of paths through the states of a single factor at the highest level. Each state in this factor generates the initial state (and path) of a group at the lower level, and so on recursively, until an image sequence is generated. Algorithm 1 provides a pseudocode description of the procedure, where R denotes the number of frames constituting a video event and j labels successive blocks in terms of unique instances. Here, the renormalisation—implicit in fast structure learning—is expressed in terms of the Dirichlet parameters of the requisite tensors: an = {d<sub>1</sub><sup>n</sup>, e<sub>1</sub><sup>n</sup>, d<sub>2</sub><sup>n</sup>, e<sub>2</sub><sup>n</sup>, ...}

### (Pseudo) Algorithm 1

// reshape and partition video frames
$\{I_1, I_2, ...\} \leftarrow I \in \mathbb{R}^{pixels \times pixels \times colours \times frames}$

$I_b \in \mathbb{R}^{(block \times colours \times R) \times T}$ : $T = \frac{frames}{R}$

for every b
[U_b, S_b, V_b] = SVD(I_b) // singular value decomposition

    $U_b \leftarrow U_b \odot S_b \in \mathbb{R}$  // scale singular variates

    $o_b^0 \leftarrow Bin(U_b) \in (0,1)$  // and quantise into bins

end for

// recursive renormalisation
while $\#(o^n) > 1$

    $\{o_1^n; o_2^n; ...\} \leftarrow o^n$  // partition into spatial blocks

    $o_b^n = \{o_{b_1}^n; o_{b_2}^n; ...\}$ : $o_{b_{\epsilon}}^n \in (0,1)$

    for every b  // accumulate unique blocks
        $j = unique(o_b^n) \in \mathbb{N}^{1 \times T}$  // find unique blocks

        for every $\tau$
            $a_{*,j(\tau)}^{n,g} = o_{b_g}^n$ : $pa(g) = f = j(\tau)$

            $b_{j(\tau+1),j(\tau),u}^{n,f} = 1. \text{ s.t. } b_{j(\tau+1),j(\tau),j<u}^{n,j} = 0$
        end for
    end for

    $\{o_1^n, o_2^n, ...\} \leftarrow o^n$  // partition into temporal blocks

    $o_{\tau}^{\prime\prime} \in (0,1)$

    for every t  // accumulate unique events
        $s_{\tau}^n = P(s_0|o_{\tau}^n, a^n, b^n)$  // initial states
        $u_{t}^n = P(u|o_{t}^n, a^n, b^n)$  // and paths
        $o_{\tau}^{n+1} \leftarrow (s_{\tau}^n; u_{\tau}^n)$  // concatenate
    end for

end while

### Description

By partitioning each sequence into nonoverlapping pairs—during the time-scale transformation at successive levels—one effectively halves the length of the sequence when ascending from one level to the next. From the perspective of generating sequences, this means that a state at one level generates two successive states at the lower level: by generating the initial state and the path to the second state.

The ensuing RGM acquires a definitive feature of such models; namely, a separation of temporal scales, in which there are two (or more) belief updates for every update at the level above. This means that higher levels encode sequences of sequences of sequences that can be regarded as episodes of successive events. From the perspective of recognition or classification, an image sequence is successively compressed—with a coarse graining or blocking over space and time—into a succession of events. This furnishes an event-based representation that generalises the object-based representations of the preceding section. Note that this kind of RGM compresses images or scenes that may involve multiple objects or, indeed, causes that may not have the attribute of objecthood; such as textures and backgrounds.

During inference, the separation of temporal scales manifests a particular kind of reactive message passing (Bagaev and de Vries, 2021; Hewitt et al., 1973). Because each level generates a small sequence (here pairs), the variational message passing depicted in Figure 2 is scheduled as follows: at the highest level, priors are passed to the level below to generate two iterations. After two belief updates, the ascending messages are returned to the higher level to form a posterior over events. However, before the lower level can respond, it has to query its lower level, waiting for two iterations before updating its beliefs, and so on, down to the first level. This means any given level receives messages or requests from the level above—and responds to those requests—at a slower rate than it exchanges messages with its subordinates. In short, lower levels update their beliefs more quickly, in a way that rests upon an asymmetry in the frequency of hierarchical message passing—an asymmetry that characterises message passing in the real neuronal networks (Bastos et al., 2015; Hasson et al., 2008; Kiebel et al., 2008; Pefkou et al., 2017).

### 2.1 A worked example

To illustrate the basic architecture of this RGM, we used a short video sequence of a Dove flapping her wings. The original video was down-sampled to 32 frames, where each frame comprised 128×128 pixels with three TrueColor channels. The first scaling transformation—from images to discrete state-space—used the same nearest-neighbour block transformation as in the previous section; however, here, we blocked each image into 4x4 blocks, generating an RGM with two hierarchical levels. Crucially, singular value decomposition operated on successive pairs of images (c.f., spatiotemporal receptive fields). This simply involved reshaping the tensors for each image block to concatenate colour and time before applying a singular value decomposition. The ensuing singular vectors therefore span three colours and two time points, compressing the video into 64 time-colour-pixel voxels. The remaining scaling transformations constructed the requisite likelihood and transition matrices as described in Algorithm 1.

Figure 10 shows the first frame from the original video and the reconstructed frame following compression using the same format as Figure 4. Figure 11 illustrates the generation of a movie with 128 frames or 64 voxels from a structure learned from compressing a video of 64 frames (a cycle through two flaps of the wings). The RGN has compressed each cycle into eight events, repeated four times during generation. The upper right panel shows the discovered transitions among these events. In this instance, we have a simple orbit or closed path, where the last event transitions to the first.

The upper left panel depicts the posterior distribution over states at the highest level in image format; here, showing four cycles. These latent states then provide empirical priors over the initial states of the four image quadrants at the subordinate level (via D). The accompanying predictive posterior over paths (via E) shows that each of the four paths was constant over time; thereby generating predictive posteriors over the requisite states at the first level (i.e., singular variates) and, ultimately, the posterior predictions in pixel space. The first and last generated images are shown in the lower row.

<image of dove/>
<second image of dove/>

Figure 10: A Dove in flight. This figure shows a frame from a movie of a (digital) Dove flapping her wings. The left panel is a TrueColor (128×128 pixel, RGB) image used for structure learning, while the right panel shows the corresponding posterior prediction following discretisation. This example used a tessellation of the pixels into 32×32 voxels, with a temporal resampling of R = 2: i.e., successive pairs of (32×32 pixel) image patches where grouped together for singular value decomposition. Singular variates took 9 discrete values (centred on zero), for a maximum of 32 singular vectors. The locations of the image patches are shown with small red dots (encircled in white). The larger dots correspond to the centroids of blocks, following the first block transformation at the second level of the ensuing RGM.

<Figure 11/>
Figure 11: Generating movies. Following structure learning based upon two cycles of wing flapping (i.e., 64 frames or 32 time-colour-pixel voxels), an RGM was used to generate posterior predictions over 128 video frames; namely, four flaps. The structure learned under this RGM compressed each cycle into eight events. The format of this figure will be used in subsequent examples: the upper right panel shows the discovered transitions among (high level) events. In this instance, we have an orbit, where the last state transitions to the first. The upper left panel depicts the posterior distribution over states at the highest level in image format; here, showing four cycles. These latent states then provide empirical priors over 64 initial states of the four image quadrants at the subordinate level, depicted in the predictive posterior panel below. The accompanying predictive posterior over paths at this level (on the right) shows that each of the four paths was constant over time; thereby generating predictive posteriors over the requisite states at the first level (i.e., singular variates) and, ultimately, the posterior predictions in pixel space. The first and last generated images are shown in the lower row.

Figure 11 illustrates the ability of the RGM to generate video content. Conversely, Figure 12 illustrates the inference or recognition of images presented as (partial) stimuli, using the same format. The upper panels show the predictive posteriors over states (on the left) and paths (on the right), respectively. The images below correspond to the predictions in pixel space at the first time points and at the last time point. The corresponding stimuli are shown in the lower row of images. This illustration of model inversion speaks to some key biomimetic aspects.

<Figure 12/>
Figure 12: Image completion. This figure reproduces the previous figure, but presenting the model with a partial stimulus in the upper right quadrant. The likelihood mappings were equipped with small concentration parameters (of 1/32) to model any uncertainty around the events installed during structure learning. The lower rows show the posterior predictions (upper row) and stimulus (lower row) for the first and last timeframes. The key thing to take from this figure is that by the sixth video frame or third voxel (t = 3), the posterior predictive density has correctly filled in the missing quadrants—and continues to predict the stimuli veridically, by treating the missing data as imprecise or uninformative.

First, by generalising scale transformations to both space and time, we induce nontrivial posteriors over paths or dynamics. The separation into predictive posteriors over states and paths has a clear homology with the segregation of processing in the visual cortical hierarchy in the brain (Ungerleider and Mishkin, 1982). This is often cast in terms of a distinction between dorsal and ventral streams, in which the dorsal stream is concerned with ‘where’ things are in the visual scene and how they move—or can be moved (Goodale et al., 2004). In contrast, the ventral stream is responsible for encoding ‘what’ is causing visual impressions. Furthermore, higher or deeper levels of the visual hierarchy show slower stimulus-bound responses than lower levels: e.g., (Hasson et al., 2008). This is an emergent property of the (perceptual) inference demonstrated in the above example, in terms of the successive slowing of belief updating at higher levels.

In Figure 12, the stimuli presented to the RGM were restricted to the upper left quadrant. In neurobiology, this would be like presenting a moving bar in a restricted portion of the visual field (Livingstone and Hubel, 1988). Despite this partial stimulus, the top-down predictions quickly evince a form of pattern completion, effectively seeing what was not actually presented. Indeed, by the sixth frame (i.e., third voxel), the posterior predictions have filled in the missing content. This predictive capacity is reminiscent of functional magnetic resonance imaging studies of predictive processing in human subjects, in which one can record predictive activity in visual cortex that is induced by just providing one quadrant of the visual stimulus (Muckli et al., 2015).
