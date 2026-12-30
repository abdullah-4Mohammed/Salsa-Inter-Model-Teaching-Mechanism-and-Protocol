# SALSA

AI models that learn from each other.

SALSA is a mechanism and a communication protocol that let independent machine learning models teach one another, while each one keeps its own data and its own model. It is the research and development work of Abdullah Mohammed.

**Patent filed: GB2630732.2**

This repository describes SALSA, as set out in the paper *SALSA: An Inter-Model Teaching Mechanism and Protocol* (Abdullah Mohammed, 2026). It also holds the [code of the experiments](code/README.md). It contains no images and no records from any dataset.

# The Problem

Independent models often hold knowledge that other models could use but cannot receive directly. Each model is trained at its own node, on data that the node keeps private. A model at one node may recognise a pattern that another node has rarely seen, labelled or learned, while the second node is expert in something the first lacks.

Pooling the data, or sharing model weights, gradients or predictions, is often impossible or undesirable. The data may be sensitive, the models may differ in architecture, and each node needs to stay in control of what it learns.

For example, Node A recognises a pattern X reliably. Node B is expert in a different pattern Y. Node C holds many records that contain both patterns, but has few or no labels for either. Through SALSA, A helps B and C to learn X, B helps A and C to learn Y, and C can in turn share what it comes to know about a third pattern. No node sends its records or its model. In medical imaging the nodes might be hospitals, and a pattern of interest, such as a type of abnormality, is called a finding.

# What SALSA Does

SALSA lets one model describe what it knows in a structured message called a **hint**. The description names measurable properties, places and expected changes. The receiving model finds the pattern in its own data, decides whether to trust it, learns from its own evidence, and keeps what it has learned after the connection ends.

- **Data stays where it is.** Raw records are never sent, and neither are model weights, gradients or predictions for single records.
- **Models can be different.** Task models do not need the same architecture.
- **The receiver decides.** Each model accepts, reduces or rejects what it is offered.
- **Hints are tested before use.** The receiver can test a hint on its own unlabelled data, hold it when it is in doubt, and have it confirmed by a further node.
- **Learning can be undone.** If a change does not hold up, the model goes back to its last safe state.
- **Everyone can teach and learn.** Either side can send or receive, in turn or at the same time.

In [experiments](#experiments) on 112,120 public chest X-rays, three simulated hospitals without labels for the findings they learned reached an average AUROC of 0.873 and 0.867 in two sets of divisions. Federated averaging reached 0.857 and 0.854 in its best round, and distillation, which needs images shared by both sides, reached 0.876 and 0.870. The whole SALSA exchange took 262 KB, about 15,000 times less than federated averaging.

## How SALSA Relates to Other Approaches

| Approach | What is exchanged | Typical requirement | SALSA distinction |
| --- | --- | --- | --- |
| **Federated averaging and related federated learning** | Model weights or gradients, aggregated into a shared model | Compatible parameter structures for averaging, often with a central aggregator | No weights or gradients are exchanged. Task models may differ in architecture. No central aggregator is required. The communication module stacks run identical or mutually compatible versions. |
| **Federated or co-distillation** | Predictions (soft outputs) on shared or proxy inputs | A common input set on which both sides predict | The receiver learns from its own observations. The two sides do not need a common input set at exchange time, and the sender sends a description of the pattern in place of a prediction for each input. |
| **Split learning** | Intermediate activations and their gradients at a cut layer, for each sample | Aligned samples and a compatible split of the network, with continual communication | No per-sample activations are exchanged. Communication is a small number of descriptive objects. |
| **Prototype or embedding sharing** | Class prototypes or embedding vectors | A shared, aligned embedding space | A hint is built mainly from named fields, whose meaning is written down and checked at handshake. It may also carry group averages of appearance values from a public network that every node holds. No embedding of a single observation is sent, and the task models need no aligned space. |
| **Attribute-based or description-based learning (for example attribute-based zero-shot learning, concept-bottleneck models)** | Human-readable attributes or concepts that mediate between input and class | A shared attribute vocabulary and attribute annotations | Closest family in spirit. In SALSA the description is built by a peer from its own knowledge, exchanged between independent nodes, carries guidance on where to look, which evidence to expect and how much confidence to place in the hint, and is used by the receiver to learn from its own data. |
| **Central pooling of data** | Raw records | A data transfer agreement and legal basis | No raw records are transferred. |

Three properties follow from the design:

- **The exchange is readable.** A person can inspect a hint and see which pattern it describes, where to look, what to look for and how confident the sender is.
- **Task models stay independent.** Only the module stack that builds and reads descriptions is shared, in identical or mutually compatible versions. This is a lighter requirement than sharing a whole model.
- **The benefit survives disconnection.** The receiver keeps what it has learned.

# How It Works

Each participant is called a **node**. A node holds its own local data and its own model, called the **task model**. Every node runs the same SALSA components, in compatible versions, while the task models stay independent.

In SALSA, decentralization means that learning is distributed across independent local models, each trained and controlled at its own node. It does not depend on the absence of a server. Nodes can exchange hints directly, through a coordinating or aggregation server, or in a hybrid arrangement, and the protocol governs each of them.

![Two independent nodes, each with its own data and model, aligning skills, settling meanings, and exchanging hints and feedback under the SALSA communication protocol](diagrams/architecture.png)

## Design Principles

| Principle | Meaning |
| --- | --- |
| **Independent learning** | Each node keeps its own model, data and learned specialties. Task models need not share an architecture |
| **SALSA protocol** | Every node implements the same SALSA framework and a compatible communication protocol before any exchange. A hint is the product of this integrated system, not an arbitrary message |
| **Structured, descriptive communication** | Nodes exchange descriptions. Raw records, task-model parameters, gradients and logits are not exchanged |
| **Receiver-driven acquisition** | The receiver assesses each hint against its own observations and evaluates any change before keeping it |
| **Tested before use** | The receiver can test a hint on its own unlabelled observations. A hint that fails is refused, whatever confidence it claims |
| **Persistent integration** | Acquired capability stays usable when communication ends |
| **Skill before knowledge** | Every node first learns how to build and use hints on public data. Knowledge of particular findings arrives later, through hints |
| **The hint works as a whole** | A hint is one coordinated object whose elements complement one another |

## Layers and Modules

Five layers describe what every node does:

| Layer | Responsibility |
| --- | --- |
| **Local data and model** | Each node's datasets, parameters, specialties and training, under local control |
| **Representation** | Converts observations into structured descriptors that mean the same at every node |
| **Knowledge organisation** | Associates related appearances of a pattern through soft group membership |
| **Communication** | Creates and exchanges hints under a versioned protocol with feedback |
| **Learning and retention** | Adapts the receiver's model from matched local observations and keeps useful improvements |

Four technical modules implement these layers, as one pipeline:

```
Local observations → Features → Manifest → Soft grouping → Hint exchange → Interpretation → Local decision → Adaptation and evaluation if applied
```

1. **Feature extraction.** It measures the characteristics of each observation that matter for the patterns of interest, such as regions, intensity, shape, position and measurements in an image. Every node uses the agreed module, so things are measured the same way everywhere.
2. **Manifest construction.** It organises those characteristics into a manifest, a structured description with set fields.
3. **Pattern grouping.** It gives each manifest a soft membership score for each pattern group.
4. **Hint module.** It builds hints for other nodes and interprets the hints it receives.

A refinement of one module is judged by its effect on the whole pipeline. A group-specific micro-model is an optional local mechanism that isolates learning for one pattern group, so that updating one finding does not disturb another.

## Manifests

A manifest describes one observation. Its core fields are present in every manifest. Extensible fields can be added only by a coordinated update of the protocol. The values inside a field are open, so a node can describe something new without changing the structure.

An empty value means "unknown". It never means "not there".

The structure of the manifest is fixed, and its content adapts to the domain. In medical imaging, a manifest covers these families of fields:

| Family | Example fields |
| --- | --- |
| **Acquisition and frame** | View or projection; exposure or penetration (gray level); body part and layout; scale; rotation; depth of inspiration; patient position |
| **Anatomy and regions** | Anatomical regions and lung zones (upper, middle, lower; left and right); body size relative to the frame |
| **Measurements** | Quantitative ratios and distances, for example the heart-to-chest ratio |
| **Devices** | Lines, tubes and other devices |
| **Pattern descriptors** | Type of opacity (dense, patchy, nodular, hazy, dark); size; one-sided or bilateral; focal or spread out; border quality (for example a lost heart or diaphragm edge) |
| **Patient attributes** | Sex, age, where known; otherwise empty |

The manifest also carries the acquisition context, so a receiver reads an appearance under the conditions in which it was described.

**New values.** When a node meets a new value in an existing field, it announces the value's name, field and written definition. The value is used in hints only after the other node has acknowledged it.

**Appearance values.** Named measurements do not capture everything. A manifest can also hold appearance values from a public vision network that is identical at every node and used as it is, DINOv2 [5] in the imaging case. Its output is averaged over eight places of the lung area and reduced to 384 values for each place by a shared reduction, set once on public images. Each appearance value has a written description that names the manifest fields that rise and fall with it. The description explains 9% of the value's variation on average, and 63% at best. Appearance values never leave a node for a single observation. A hint carries only rounded averages over a group.

## Pattern Groups

A pattern group is a family of manifests that share characteristics. Groups are the units that hints describe and that receivers match.

- **Soft membership.** An observation can belong to several groups with different scores. The highest score is its primary group, and the other memberships are kept as weights. If groups tie, the node tests each option on the same local evidence and keeps the one that performs best.
- **Groups are not classes.** A manifest value is a vocabulary entry, a group is a local, soft organisation of manifests, and a class is a claim about what a pattern is. A class can contain several sub-groups. Class information, when a node has it, travels separately with its own confidence.
- **Staying aligned.** Nodes first align their groups on shared public data. Afterwards, a hint carries the group's manifests with its tag, a changed group is announced with its updated manifest, and the receiver can report how well a hint fitted its own patterns.

# The Hint

A hint is a structured, versioned description of a pattern group, built by the sender from its own knowledge. It is typically readable by people as well as by models.

![The parts of a SALSA hint message: a group tag, the hint content and the protocol metadata](diagrams/hint-message.png)

| Part | What it tells the receiver |
| --- | --- |
| Group tag | Which pattern group the hint is about |
| Descriptive manifests | Which family of patterns to consider, with contrasting patterns where relevant |
| Localization guidance | Where to look. It guides attention without ruling out other evidence |
| Evidence characterization | What to look for, as a quantized contrast signature and never a raw image |
| Expected effect | What the pattern changes, in which direction and by roughly how much |
| Class element | What the sender believes the pattern is, with its own confidence, when available |
| Distinguishing characteristics | How the pattern differs from look-alikes, in readable explanations |
| Group confidence | How far to rely on the hint for this group |
| Confidence history | Which nodes changed that confidence, and when |

The receiver reads these parts together. Each message also carries its protocol version, a digest that identifies the module versions, a sequence identifier, and who sent it and when.

**Confidence.** The group confidence reflects the sender's recall, accuracy and number of records for that specific group, never over all its records. The underlying figures are not disclosed. In the present form, it is the cube root of the recall, times twice the balanced accuracy minus one, times n/(n+100), where n is the number of labelled observations of the group, all measured on observations kept out of the hint.

**Confidence history.** It records which nodes' evidence changed the confidence, and when. It lets the receiver trace where a confidence came from, so that the same evidence is never counted twice.

**What a hint never carries.** Classifier weights, gradients, logits, raw pixels or individual patient records. A class label may be carried, as the sender's stated belief with a confidence, and is never fully trusted.

A hint can also carry:

- **A second set of averages.** The sender trains a simple model on one half of its observations, lets it judge the other half and the reverse, and weights each observation by that judgment. Only the averages enter the hint. Because the second set is obtained in a different way, it gives the receiver a further test of the hint.
- **A size band,** which states in one of a few ranges how common the pattern is at the sender.
- **An expected number:** of a small number of best-matching observations, for example twenty, how many really show the pattern, measured on observations kept out of the hint.

Values are expressed in standard deviations and rounded, for example to steps of 0.15 with at most seven steps in either direction. A hint is built from a minimum number of labelled observations, for example twenty.

**Hint count.** A sender need not send one hint per observation, and is not limited to one hint per group. For example, in a group of 1,000 observations, ten may have their own hint while the other 990 share one or a handful. More hints are not better in themselves.

**Several hints.** When hints about the same group come from several senders, the receiver clusters those that carry class information by the label they support. Agreement within a cluster strengthens it, the clusters compete, and the winner goes forward to the receiver's decision. Only independent sources count as agreement, and duplicates are not counted twice.

Localization guidance and evidence characterization take the form of a region and an appearance in images. In other kinds of data, the same roles are filled by fields in a record, keys in a configuration template, sections of a document, or a time window in an incident log. For example, a hint can point to the period after a service restart and describe repeated failed readiness checks to look for.

# The Protocol

The SALSA communication protocol is the shared agreement that governs the whole mechanism: the phases with their order and triggers, the manifest fields and values, the groups and hint elements, and the messages. Its purpose is that independent nodes read descriptions in the same way, with no silent reinterpretation.

- **Handshake first.** Before any exchange, the nodes check that their communication modules and schema are identical or compatible. If they are not, the exchange is rejected or clarified, never silently misread. The version lock concerns the communication stack only, and task models are not locked.
- **Agree on new values.** A new value is announced with a written definition and used only after it is acknowledged. An acknowledgement records receipt, and equivalence of meaning is confirmed separately through local checks.
- **Group registry.** A node that finds a new kind of pattern announces the group with its manifest and, where available, coarse bands for size and purity. Overlapping groups are reconciled explicitly, near-duplicates can be merged, and old groups can be retired without breaking past references.
- **Ask when unsure.** A receiver can ask for clarification and defer learning until the meaning is settled.
- **Ask another node.** A receiver can have a hint confirmed by a further node before it learns from it.
- **Trusted messages.** Messages pass between authenticated nodes, with integrity and replay protection. Stale, altered or out-of-version messages are rejected.
- **Bounded feedback.** A receiver can report how well a hint fitted its data, and separately whether it was used and what difference it made. Without reliable labels, usefulness is marked as unverified. The sender can use feedback to revise later hints, but gains no authority over the receiver.

## Messages

| Message | Purpose |
| --- | --- |
| `HANDSHAKE` | Declares module-stack version and digests, schema version, and supported manifest values; accepted or rejected |
| `VALUE_ANNOUNCE` | Announces a new manifest value with its name, field and written definition (optionally with non-private illustrative material) |
| `ACK`, `NACK`, `CLARIFY` | Acknowledges a value or hint, rejects it, or asks for clarification; the sender replies with the definition or a revision |
| `HINT` | Carries a versioned hint with its metadata and group tag; the confidence history travels inside it |
| `FEEDBACK` | Returns the receiver's reply on a hint: descriptive fit and, where legitimately measurable, local usefulness |
| `CONFIRM` | Returns a further node's result on a hint, as one rounded value, with a digest of the hint that was tested |
| `GROUP_ANNOUNCE`, `GROUP_ACK`, `GROUP_MERGE`, `GROUP_RETIRE` | Group registry messages |

## What Is Fixed and What Is Open

| State | Status |
| --- | --- |
| **Protocol definitions: field list, message types, schema, hint whitelist** | Fixed by protocol version |
| **Learned skill of the four modules: describing observations, filling manifests, grouping, building and reading hints** | Learned in Phases 0 and 1 on public data, then released as a digest-identified version |
| **Vocabulary: values within fields** | Open; extended through acknowledged announcements |
| **Local task parameters** | Independent at each node |

## How a Hint Travels

```
Construct and validate → Send → Verify compatibility → Interpret and match → Form candidate targets → Weigh confidence → Decide
```

![A hint passing from one node to the other in both directions, with clarification, a confidence decision, and feedback on the way back](diagrams/hint-exchange.png)

The sender builds the hint, checks it against the protocol and sends it. The receiver verifies compatibility, matches the hint to its own data, can test it, and takes its decision. Feedback can then go back to the sender. The same steps run in the other direction, and both can happen in the same period.

# Learning Phases

![The initialization phases 0 to 2, followed by the recurring phases 3 and 4](diagrams/learning-phases.png)

| Phase | What happens |
| --- | --- |
| 0 | Each node learns on its own how to build and use hints, on public labelled data whose findings differ from the later target findings. The result is a reusable skill, not a classifier for private findings |
| 1 | The nodes practise exchanging hints on shared public data, in both directions, and align the meaning of their groups. The communication stack is then released as a digest-identified version |
| 2 | Each node trains its own task model on its own labelled data |
| 3 | New local data arrives, or a settled announcement requires a change. The node updates its features, manifests and groups, learns locally and settles new meanings |
| 4 | The nodes exchange hints in both directions, repeating while local evidence shows improvement |

Phases 0 to 2 are the setup. Phases 3 and 4 repeat, driven by events at the nodes:

| Event | Consequence |
| --- | --- |
| **Data added at a node** | Phase 3 runs automatically at that node |
| **New outcomes from Phase 3 (including settled new manifest values)** | Phase 4 is triggered automatically |
| **No new data and no required update** | Phase 4 may repeat while local evidence shows improvement |
| **A settled peer announcement requires a local update** | Return to Phase 3 before exchanging hints that rely on the change, even without new data |
| **New manifest value from Phase 3** | Announced and acknowledged on both sides before Phase 4 uses it |

Phase 4 rounds stop when local improvement ceases. Each node carries forward its task knowledge, manifests, groups, vocabulary, agreed definitions and confidence history.

# How the Receiver Decides

![The receiver's decision path, from matching a hint to keeping or rolling back the change](diagrams/receiver-decision.png)

1. **Match.** The receiver compares the hint with manifests of its own observations. Each observation gets a graded match. In the present form, the receiver scales its descriptors by its own averages and spread, so one hint adapts to receivers with different equipment or populations. A reader, learned in Phase 0 on other findings, turns the match scores, the confidence and the size band into a soft target.
2. **Prepare.** It turns credible matches into soft learning targets. Weak matches count for less than strong ones. Nothing in the model has changed yet.
3. **Compare confidence.** If the receiver already has a label, the hint's confidence competes with the confidence of that label, and a stronger hint can replace it. If it has no label, the sender's group confidence, or the winning cluster's, decides.
4. **Accept, reduce or reject.** A rejected hint changes nothing. An accepted hint adapts the receiver's model on its own observations. A reduced one does the same with less weight.
5. **Check.** The receiver saves its last safe state first, then compares before and after, on the target group and on the other groups affected, so that a gain in one group does not hide a loss in another.
6. **Keep or roll back.** If the result holds, the learning is kept. If not, the model, any changed labels and everything else the hint changed are restored together.

**Label levels.** A receiver may hold no labels for the finding, a few, or many. With none, it relies on hints, its own unlabelled observations and its hint skill. With some or many, the hint complements its own labels.

A sender may be faulty or mistaken. The tests below, the confidence contest, rollback and the confidence history limit its effect. No claim of robustness against a deliberate attack is made.

## Testing a Hint Before Use

Confidence is the sender's own statement about its hint. When the receiver holds no label, nothing competes with it, so a wrong hint with a high confidence could be learned. The receiver can therefore test the hint itself, on its own observations, without any label and before any learning.

![The test of a received hint: agreement of its parts, fit to its name, and the review of a hint in doubt](diagrams/hint-test.png)

- **Do the parts agree?** The parts of a true hint describe the same pattern, so they point at the same observations. If two parts that should agree rank the observations differently, the hint is rejected.
- **Does the hint fit its name?** Each class has a short written definition, with the expected direction of named fields. For an enlarged heart, the heart is wide compared with the chest. The hint should fit its own definition better than the definitions of other classes.
- **Is it a known pattern under another name?** A hint that closely resembles a pattern the receiver already knows by a different name is suspicious.

The last two answers are joined into one score with a low and a high limit, learned in Phase 0 on other findings. Below the low limit the hint is rejected, above the high limit it goes on to the confidence decision, and between them it is in doubt. A rejection stands whatever confidence the hint claims.

**Hints in doubt.** A hint in doubt is held, and changes no model and no label. The receiver shows a small number of its best-matching observations, for example twenty, to a reviewer at its own site, who can be a person or an automated check that does not depend on the hint. The observations never leave the receiver. The hint is accepted if the count reaches a set minimum and a set share of the sender's expected number. For example, if the sender expects fourteen of twenty and the share is one half, seven are enough. A sender that overstates its expected number makes its own hint harder to accept.

## Confirmation by a Further Node

Another node can take the place of the reviewer. The receiver passes the hint, unchanged, to a further node that has its own labels for the class.

![A receiving node passing a hint to a further node, which returns one rounded result and a second hint](diagrams/hint-confirmation.png)

The further node tries the hint on its own labelled observations and answers with one rounded number, for example 0.95, meaning that the hint reaches 95% of what its own hint reaches there. It sends no observations, no labels, no single predictions and no model parameters. It also sends its own hint, and the receiver checks whether the two hints rank its own observations alike, allowing for how steady a hint built from few records can be.

If both the number and the comparison support the hint, it is accepted. If neither does, it is rejected. If they differ, it stays in doubt, and another node or a reviewer can settle it. One further node that always says yes cannot push through a hint that the comparison contradicts. A receiver can ask about hints in doubt only, or about every hint. In the tests, asking about every hint worked better.

## Measuring the Gap Between Two Nodes

A genuine hint loses some of its strength when two nodes use different equipment, serve different populations or label in different ways. Two nodes can first measure the gap between them, on findings that both already know from public data, and judge a new hint against it. It is like two people who first compare how they describe things that both know.

![Two nodes measuring their usual share and usual likeness once, then giving two answers for each new hint](diagrams/measured-gap.png)

- **Usual share and usual likeness.** The further node shows how much of its strength a genuine hint normally keeps at its site, and the receiver sees how alike genuine hints of the two nodes normally rank its observations.
- **The gap decides which rule applies.** When the usual likeness is high, the rule of the previous section is used. When it is low, the new hint is judged against the gap. The choice follows from the measurement, not from who the nodes are.
- **Only what is particular counts.** The part that hints for different findings have in common is taken out before two hints are compared.
- **Two answers.** The further node and the receiver each answer yes, no or not sure. Two yes accept the hint and two no reject it. Otherwise another node can be asked, and three of the four answers settle it.
- **A safeguard.** The receiver never expects less than a set floor, so a dishonest node gains little by sending worthless hints to make the gap look large.

# After the Connection Ends

![A receiving node using its retained knowledge on a new observation, with no link to the sender](diagrams/after-disconnection.png)

What the receiver has learned is its own. It handles new observations with its own model, without further hints and without any service from the sender. Its earlier strengths stay available too.

A receiver can also keep an accepted hint beside its adapted model and join the two at inference, for example with a weight of one quarter for the adapted model and three quarters for the match with the stored hint. The adapted model is complete on its own: in the tests it reached 0.872 without any hint, against 0.873 for the two together.

# Privacy

Hints and feedback can still reveal something about the data they summarise. A hint built from a very small group reveals more than one built from many. SALSA includes these measures:

- A whitelist of permitted fields, with no pixels, patient records, weights, gradients or logits.
- Rounding of hint values, and a minimum group size for building a hint.
- Only non-private schematic material may accompany a value announcement, never private images.
- A further node returns one rounded value, its own hint and a rounded steadiness value.
- Observations shown to a reviewer stay at the receiver.

No privacy guarantee is claimed for the design as described. Formal protection, such as differential privacy applied to hint statistics, can be added within the protocol.

# Experiments

## Setup

The mechanism was tested on chest X-rays. The public NIH ChestX-ray14 collection [1], with 112,120 images, was divided into a public part, three simulated hospitals with different task models, and a test set. Three findings were the targets: enlarged heart, fluid around the lung, and air around the lung. They were left out of all shared training. All choices were made on eleven other, public findings. The labels of the collection were read from radiology reports by software. The receiving hospital had no labels for the target finding.

| Part | Details |
| --- | --- |
| Division of the data | A quarter of the patients form the public part. Each hospital holds a fifth of the patients, and the remaining patients form the test set. No patient belongs to two parts |
| Exchanges | Each hospital holds labels for one of the three findings and sends a hint for it to the other two. This gives six exchanges in each division |
| Task models | ResNet-18 [2], DenseNet-121 [3] and EfficientNet-B0 [4], one at each hospital |
| Description of an image | 46 named measurements, 20 named kinds of evidence in each cell of a 12 × 12 grid over the lungs, and appearance values from DINOv2 [5], used as it is. The anatomy is found with a public segmentation network [6, 7] |
| Shared training | The network that recognises the named evidence is trained once, with six passes over the public images |
| SALSA receiver | Trains a copy of its own model for ten passes over its own images, with soft targets derived from the hint |
| Federated averaging [8] | ResNet-18 at every hospital, 15 rounds with one pass per round |
| Distillation | The sender's own model scores 23,225 shared public images, and a copy of the receiver's own model learns from these scores for ten passes per finding |
| All data pooled | ResNet-18 trained with the labels and images of all three hospitals for five passes |
| Starting point | All methods start from weights trained on the same public images |
| Hardware | One AWS EC2 g5.2xlarge instance, with one NVIDIA A10G graphics processor (24 GB), 8 vCPUs and 32 GB of memory |

Accuracy is reported on two sets of three divisions of the patients, each first used after the choices for it were fixed. The test of hints is reported on six divisions. The confirmation by a further node is reported on the second set, and on a third and a fourth set of three divisions when the further node comes from another collection.

**AUROC** is the area under the receiver operating characteristic curve. It is 0.5 for guessing and 1.0 for a perfect ranking. **Recall** is the share of true cases found when 10% of the other images raise an alarm.

## One Exchange, Step by Step

This exchange belongs to one division of the first set, and the finding is fluid around the lung.

| Step | What happened |
| --- | --- |
| Sender | Hospital B, with a DenseNet-121 and 22,373 images, 2,488 of them labelled with fluid around the lung |
| Receiver | Hospital A, with a ResNet-18 and 22,557 images, and no labels for this finding. Both have learned the hint skill on public images that show none of the three target findings, and both run the same communication stack |
| The hint | The lungs appear smaller, the lower part of the lungs is brighter, and dense white areas are much more frequent than usual. It also holds the places to look, appearance values, a second set of averages, a class element, distinguishing characteristics, a confidence of 0.75, a confidence history and a size band. The whole message takes 43,867 bytes and holds no image, no record and no model parameter |
| Do the parts agree? | Yes. The three rank correlations are 0.84, 0.74 and 0.92, and the limits are 0.48, 0.32 and 0.66 |
| Does it fit its name? | It fits the written definition better than 12 of the 13 other definitions. It also resembles consolidation, which Hospital A already knows, so the hint is in doubt and is held |
| Settling the doubt | The 20 best-matching images are reviewed, with recorded labels in the place of the reviewer. Hospital B had stated that 15 of 20 should show the finding, so at least 12 are needed. The review finds 14, and the hint is accepted |
| Learning | Hospital A turns the match of each of its images into a soft target and trains its task model on them for ten passes |
| Result | On 17,467 images of other patients, 2,040 of them with fluid around the lung, the adapted model reaches an AUROC of 0.840 on its own. Together with the stored hint it reaches 0.839, and it finds 52% of the cases when 10% of the other images raise an alarm |
| Same hint, values scrambled | 0.523, close to guessing |

In the same division, Hospital A sends Hospital B a hint for enlarged heart, which Hospital B has no labels for. This hint fits its definition clearly and is accepted at once. Hospital B then reaches 0.893, and finds 66% of the cases at the same rate of alarms.

## Accuracy

Average of the first set of divisions. The last two columns give the training passes over images needed for all three findings, beyond the shared starting weights and each hospital's own model.

| Method | AUROC | Recall | Passes, public images | Passes, own images |
| --- | --- | --- | --- | --- |
| **SALSA, with appearance values and both sets of averages** | 0.873 | 0.620 | 6 | 30 |
| **SALSA, adapted model alone** | 0.872 | 0.609 | 6 | 30 |
| **SALSA, stored hint alone** | 0.870 | 0.614 | 6 | 0 |
| **SALSA, without these two additions** | 0.860 | 0.571 | 6 | 30 |
| **Federated averaging, last of 15 rounds** | 0.838 | 0.563 | 0 | 15 |
| **Federated averaging, best round, picked with test labels** | 0.857 | 0.585 | 0 | 15 |
| **Distillation** | 0.876 | 0.636 | 30 | 0 |
| **All data pooled, with labels** | 0.891 | 0.679 | 0 | 5 |

The receiving hospitals learned three findings without labels for them, without shared images at exchange time, and each with its own model architecture. On average SALSA scored above federated averaging, also when its best round was picked with the test labels, and came within 0.003 of distillation. The adapted model needs no hint after the exchange and scores nearly the same alone. By finding, distillation was clearly ahead for fluid around the lung, and SALSA for air around the lung.

The second set of divisions uses the same methods, unchanged.

| Method, second set of divisions | AUROC | Recall |
| --- | --- | --- |
| **SALSA, with appearance values and both sets of averages** | 0.867 | 0.602 |
| **SALSA, adapted model alone** | 0.867 | 0.602 |
| **SALSA, stored hint alone** | 0.862 | 0.596 |
| **Federated averaging, last of 15 rounds** | 0.833 | 0.572 |
| **Federated averaging, best round, picked with test labels** | 0.854 | 0.585 |
| **Distillation** | 0.870 | 0.635 |
| **All data pooled, with labels** | 0.885 | 0.673 |

The order of the methods is the same. In the second set, distillation was clearly ahead for enlarged heart and for fluid around the lung, and SALSA for air around the lung.

**Shared images.** Distillation depends on how many images both sides share. Over three transfers to the smallest model, it scored 0.874 with 23,225 shared images, 0.870 with 8,000, 0.859 with 2,000 and 0.838 with 500. SALSA scored 0.854 with none at exchange time.

**Number of passes.** The numbers of passes are settings of the tests. On the second set, distillation reached 0.870 with 6 passes over the public images for all three findings, 0.871 with 15 and 0.870 with 30. SALSA's stored hint reached 0.862 with 6 passes, 0.861 with 12 and 0.861 with 18. More public training changed neither method.

**Outside hospitals.** The trained models were also scored on images from three other collections. AUROC is given for enlarged heart / fluid around the lung / air around the lung.

| Collection | Images | SALSA | Federated averaging | Distillation |
| --- | --- | --- | --- | --- |
| **Indiana University** [9] | 3,818 | 0.863 / 0.907 / 0.756 | 0.859 / 0.921 / 0.754 | 0.882 / 0.941 / 0.776 |
| **CheXpert Plus, Stanford** [10] | 1,000 | 0.794 / 0.810 / 0.725 | 0.762 / 0.803 / 0.691 | 0.789 / 0.844 / 0.711 |
| **VinDr-CXR, two hospitals in Vietnam** [11] | 1,009 | 0.836 / 0.859 / 0.891 | 0.851 / 0.909 / 0.726 | 0.892 / 0.939 / 0.821 |

Air around the lung appears in only 23 of the Indiana images and 18 of the VinDr-CXR images.

## What Each Method Needs

|  | SALSA | Distillation | Federated averaging |
| --- | --- | --- | --- |
| **Same images on both sides at exchange time** | Not needed | Needed: 23,225 | Not needed |
| **Same model architecture at every site** | Not needed | Not needed | Needed |
| **What travels** | A description of the finding | An answer for every shared image | All model weights, both ways, in every round |
| **What the receiver learns from** | Its own images | The shared images | Its own images and labels |
| **Test of a message before learning** | Yes, without labels | Not part of the method | Not part of the method |
| **Prepared once beforehand** | A shared way of describing images, and a public vision network of 1.2 GB | Public starting weights | Public starting weights |
| **Data sent, three hospitals** | 262 KB, or 783 KB with every hint confirmed | 557 KB | 4.03 GB |
| **Average AUROC, two sets** | 0.873 and 0.867 | 0.876 and 0.870 | Best round 0.857 and 0.854, last round 0.838 and 0.833 |

A hint holds averages and takes about 44 KB, whatever the size of the model that it helps to train. Federated averaging sends about 15,000 times more than SALSA.

## Testing of Hints

Every wrong hint in this test claimed the same high confidence as the genuine ones. The table covers six divisions of the patients, with recorded labels in the place of the reviewer. The test was learned on public findings only.

| Hint | Accepted at once | In doubt | Accepted after the review |
| --- | --- | --- | --- |
| **Genuine** | 63.9% | 34.7% | 95.1% |
| **False name, real pattern known to the receiver** | 1.1% | 16.2% | 2.4% |
| **False name, real pattern not known** | 8.8% | 35.9% | 12.3% |
| **Scrambled values** | 0.0% | 0.0% | 0.0% |
| **Built from random labels** | 0.0% | 0.0% | 0.0% |
| **All values reversed** | 13.9% | 19.4% | 13.9% |

Every scrambled hint and every hint built from random labels was rejected, without a label and without a reviewer. Apart from reversed hints, the highest share of wrong hints accepted at once is for a false name whose real pattern the receiver has never seen. A further node lowers it.

## Confirmation by a Further Node, Same Collection

Every hint was sent to one further node, and no reviewer took part. The further node was independent of the sender and held images from the same collection. The 72 genuine hints come from three hospitals, three findings and three divisions. Every wrong hint again claimed the same high confidence as a genuine one. The rule and its limits were fixed on public findings before these divisions were used. The table gives the share of hints accepted / in doubt / rejected, in %.

| Further node | Genuine | False name, known pattern | False name, unknown pattern |
| --- | --- | --- | --- |
| **None, test by the receiver alone** | 66.7 / 31.9 / 1.4 | 1.7 / 16.2 / 82.1 | 8.3 / 33.3 / 58.3 |
| **Honest** | 100.0 / 0.0 / 0.0 | 2.6 / 2.6 / 94.9 | 4.6 / 3.7 / 91.7 |
| **Honest, with 60 cases, one in five of them unmarked** | 100.0 / 0.0 / 0.0 | 3.0 / 8.1 / 88.9 | 8.3 / 4.2 / 87.5 |
| **Always says yes** | 100.0 / 0.0 / 0.0 | 2.6 / 97.4 / 0.0 | 7.4 / 92.6 / 0.0 |
| **Always says no** | 0.0 / 100.0 / 0.0 | 0.0 / 2.6 / 97.4 | 0.0 / 7.4 / 92.6 |

- **Genuine hints.** With an honest further node, all 72 genuine hints were accepted without a reviewer, against 66.7% with the receiver's test alone.
- **Wrong hints.** An honest further node led to 96.9% of the wrong hints being stopped, which means held in doubt or rejected, against 95.8% without one. No scrambled, random-label or reversed hint was accepted in this setting. The wrong hints that passed were consolidation sent as fluid around the lung, and emphysema sent as air around the lung. In both pairs the two findings look alike.
- **A dishonest further node.** One that always says yes gains little, because the receiver's own comparison still disagrees and the hint stays in doubt. One that always says no cannot get a genuine hint rejected. In both cases it acted alone, with an honest receiver.
- **Which hints to confirm.** Asking only about hints in doubt gave 98.6% of the genuine hints accepted and 95.8% of the wrong hints stopped. Asking about every hint gave 100.0% and 96.9%.
- **Outside hospitals as receivers.** With Indiana, CheXpert Plus and VinDr-CXR as receivers, and a sender and an honest further node from ChestX-ray14, all genuine hints were accepted, and 96.4%, 96.0% and 96.4% of the wrong ones were stopped.
- **Two hints read together.** Matching with both stored hints, by the average of their ranks and without training, raised the average AUROC from 0.862 to 0.867 and recall from 0.596 to 0.607. AUROC rose in all 18 cases.
- **Data sent.** One confirmation takes at most 90 KB. With every hint confirmed, the whole exchange between three hospitals takes 783 KB, about 5,100 times less than federated averaging.

## Confirmation by a Further Node, Another Collection

The measured gap was tested with three other collections as the further node: the Indiana collection and the samples of CheXpert Plus and VinDr-CXR. Sender and receiver came from ChestX-ray14. The findings are enlarged heart and fluid around the lung, and with CheXpert Plus also air around the lung, which has too few cases in the other two. The limits were learned on public findings. The table gives the share of hints accepted / in doubt / rejected, in %.

| Rule and further node | Divisions | Genuine | Wrong hints |
| --- | --- | --- | --- |
| **Fixed limits of the same-collection rule, honest: Indiana** | Third set | 83.3 / 16.7 / 0.0 | 0.6 / 2.9 / 96.5 |
| **Fixed limits of the same-collection rule, honest: CheXpert Plus** | Third set | 30.6 / 58.3 / 11.1 | 0.0 / 4.6 / 95.4 |
| **Fixed limits of the same-collection rule, honest: VinDr-CXR** | Third set | 0.0 / 45.8 / 54.2 | 0.0 / 0.0 / 100.0 |
| **Measured gap, honest: Indiana** | Third set | 100.0 / 0.0 / 0.0 | 3.2 / 49.7 / 47.1 |
| **Measured gap, honest: CheXpert Plus** | Third set | 72.2 / 27.8 / 0.0 | 1.4 / 39.0 / 59.7 |
| **Measured gap, honest: VinDr-CXR** | Third set | 58.3 / 41.7 / 0.0 | 1.2 / 45.3 / 53.5 |
| **Measured gap, honest: Indiana** | Fourth set | 100.0 / 0.0 / 0.0 | 3.4 / 47.1 / 49.4 |
| **Measured gap, honest: CheXpert Plus** | Fourth set | 90.3 / 9.7 / 0.0 | 1.7 / 35.4 / 62.8 |
| **Measured gap, honest: VinDr-CXR** | Fourth set | 66.7 / 33.3 / 0.0 | 2.0 / 42.2 / 55.7 |
| **Measured gap, another node asked in doubt, two findings** | Third set | 100.0 / 0.0 / 0.0 | 3.0 / 33.8 / 63.2 |
| **Measured gap, another node asked in doubt, two findings** | Fourth set | 100.0 / 0.0 / 0.0 | 3.3 / 30.3 / 66.4 |
| **Measured gap, always says yes and misstates the gap: all three** | Fourth set | 89.9 / 10.1 / 0.0 | 4.4 / 95.6 / 0.0 |
| **Measured gap, always says no: all three** | Fourth set | 0.0 / 100.0 / 0.0 | 0.0 / 39.0 / 61.0 |

- **What the gap changes.** With fixed limits, the outside hospitals accepted 31 of 84 genuine hints and stopped 99.8% of the wrong ones. With the measured gap, 273 of 336 genuine hints were accepted, 63 stayed in doubt and none was rejected, and 97.9% of the wrong ones were stopped.
- **By finding.** All 144 genuine hints for enlarged heart were accepted. For fluid around the lung, 108 of 144 were accepted: all 96 with Indiana and CheXpert Plus, and 12 of 48 with VinDr-CXR. For air around the lung, 21 of 48 were accepted. Of the 50 wrong hints that passed, 48 were collapsed lung, consolidation or thickened pleura sent as fluid around the lung, all of which whiten the lower lung.
- **Asking another node.** For enlarged heart and fluid around the lung, which all three outside hospitals know, taking a hint in doubt to a second one led to all genuine hints being accepted. 97.0% and 96.7% of the wrong ones were stopped in the third and the fourth set.
- **The measured gap.** The usual likeness was 0.59 to 0.68 between hospitals of one collection, and 0.22 to 0.45 between two collections. The boundary is 0.5, so the gap chose the intended rule for every pair. Hospitals of one collection keep the same-collection rule, which accepted all 144 genuine hints and stopped 96.7% and 96.6% of the wrong ones in the third and fourth sets.
- **The safeguard.** A further node that says yes to every hint, and sends worthless hints for the known findings, would have brought 16.4% of the wrong hints of the fourth set through without the safeguard. With it, 4.4% passed.
- **Data for the gap.** Measuring the gap takes about 45 KB for each shared finding, once for each pair of nodes.

## Running Time

One hospital, on the NVIDIA A10G, with ResNet-18 at every hospital and 22,378 images at the receiver.

| Running time | SALSA | Distillation | Federated averaging |
| --- | --- | --- | --- |
| **One finding** | 112 s | 113 s | Not separate |
| **Two findings** | 225 s | 227 s | 175 s for all three findings |

The running time of SALSA covers building the hint (about 3 seconds), matching it to the stored descriptions of the receiver's images (about 1 second), and training a copy of the receiver's model for ten passes. Distillation also trains for ten passes per finding. Federated averaging learns all findings together in 15 rounds, and its time is the share of one hospital. The times do not include, for example, the network transfer, the test and confirmation of a hint, the sender's scoring of the shared images in distillation, and the training on public images that comes before any exchange, which includes SALSA's shared way of describing images.

## What the Experiments Cover

The experiments were run on chest X-rays. They cover the following parts of the mechanism:

- The description of observations by named fields and appearance values.
- The building and exchange of hints, with both sets of averages.
- The matching and reading of hints, and the receiver's learning without labels for the target finding.
- The testing of hints, the review of hints in doubt with recorded labels as the reviewer, the confirmation by one independent further node with images from the same collection as the sender, and the comparison of two hints.
- The measured gap, the choice of the rule by the gap, the comparison of what is particular to a hint, and the safeguard, with one further node from each of three other collections, and the question to another node about a hint in doubt.
- Inference after the exchange, with the adapted model alone and together with the stored hint.

## Code

The code of these experiments is in the [code](code/README.md) folder, with the steps to run it.

## Data Sources

This repository contains no images and no records from any dataset. The NIH ChestX-ray14 collection [1] and the chest X-ray collection of Indiana University [9] are publicly available from their providers. The images of ChestX-ray14 were provided by the NIH Clinical Center. CheXpert Plus [10] is available from Stanford for non-commercial research, after registration. VinDr-CXR [11] is available from PhysioNet [12] to credentialed users who sign its data use agreement.

This research used data provided by the Stanford Center for Artificial Intelligence in Medicine and Imaging (AIMI). AIMI curated a publicly available imaging data repository containing clinical imaging and data from Stanford Health Care, Stanford Medicine Children's Health, University HealthCare Alliance, and Packard Children's Health Alliance clinics, provisioned for research use by the Stanford Medicine Research Data Repository (STARR).

## References

1. X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, R. M. Summers. ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. CVPR, 2017.
2. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.
3. G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. Densely Connected Convolutional Networks. CVPR, 2017.
4. M. Tan, Q. V. Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.
5. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193, 2023.
6. H. Zhao, J. Shi, X. Qi, X. Wang, J. Jia. Pyramid Scene Parsing Network. CVPR, 2017.
7. J. P. Cohen et al. TorchXRayVision: A Library of Chest X-Ray Datasets and Models. MIDL, 2022.
8. H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS, 2017.
9. D. Demner-Fushman et al. Preparing a Collection of Radiology Examinations for Distribution and Retrieval. Journal of the American Medical Informatics Association, 23(2):304–310, 2016.
10. P. Chambon et al. CheXpert Plus: Augmenting a Large Chest X-ray Dataset with Text Radiology Reports, Patient Demographics and Additional Image Formats. arXiv:2405.19538, 2024. Dataset: https://doi.org/10.71718/6nvz-pm34.
11. H. Q. Nguyen et al. VinDr-CXR: An Open Dataset of Chest X-Rays with Radiologist’s Annotations. arXiv:2012.15029, 2020. Dataset: PhysioNet, version 1.0.0, 2021. https://doi.org/10.13026/3akn-b287.
12. T. Pollard et al. PhysioNet as a Global Platform for Biomedical Research. Nature Health, 1(8):792–795, 2026. doi:10.1038/s44360-026-00096-z.

# Where It Can Apply

The structure of manifests and hints is set by the protocol, and their content adapts to the field:

- Medical imaging and other kinds of imaging
- Community and incident records
- Documents
- Configuration templates, such as container orchestration templates
- Fashion
- Robotics, autonomous vehicles, drones and other autonomous systems

# The Name

The name comes from salsa dancing, where one partner leads and the other follows. The leader does not move the follower's feet. The leader gives a hint, and the follower reads it and answers with their own movement. Shared timing holds the dance together.

SALSA models these roles. The sending node leads, the receiving node follows, and the hint passes between them. The communication protocol is the timing that both sides share. Unlike most dances, the roles can change at any time, because every node can lead and follow.

# Ownership

SALSA, SALSA Inter-Model Teaching Mechanism and SALSA Communication Protocol are names used by Abdullah Mohammed.

# Contact

Abdullah Mohammed, abdullah.4mohamed@gmail.com

# License

Copyright (c) 2026 Abdullah Mohammed. SALSA is available under the [SALSA Research License](LICENSE.md).

- **Research:** free for non-commercial research, with credit to Abdullah Mohammed.
- **Commercial use:** needs a written agreement first. Contact abdullah.4mohamed@gmail.com.
- **Work built on SALSA:** stays under the same license when it is shared.
- **Patents:** filed patent GB2630732.2, under the UK Intellectual Property Office (UKIPO). Research use is permitted, and no commercial patent rights are granted.
- **Datasets:** belong to their providers and keep their own terms.
