# Free V2 · One adaptive initialization decision

Inspect the fixed F design for a correctable structural weakness using only supplied initial summaries. F already includes geometric, coarse and stress references and prior reinforcement. Minimize the all-case mean OC step count capped at 500. Maintain the genuine convergence count and mean compliance improvement relative to F across cases. These outcomes are unknown at decision time. Use the following hypotheses as guidance, not guarantees.

## Diagnose F

Find the strongest residual weakness in F. Compare regional density and width with peer regions. Check whether reference votes, corridor coverage, force and path bridge shares support the same interpretation. Account for prior enhancement, reference disagreement, grayness and the amount of material available. Treat geometric alignment as a clue. It does not establish that a member carries load.

## Global contrast

Consider alpha 0.98 to soften a strongly polarized layout when the references still support competing routes that may be suppressed. Consider alpha 1.02 to sharpen a coherent but diffuse layout only if plausible weak alternatives are unlikely to be lost. A fragile link alone is not a reason to sharpen. Neither volume fraction nor grayness alone determines the direction. If the issue is confined to one location, consider a local action instead.

## Local reinforcement

Consider direct reinforcement for an underfilled gap or narrow connection with remaining room, support from the references and evidence of a bridging role. Check how much F already enhanced it. Choose beta 0.04 for a limited correction, 0.08 for an intermediate fill, or 0.12 only when a substantial deficit remains and the volume compensation is defensible. Smaller changes can still cause losses. Select a single dose without trial solves.

## Target selection

Compare a small, well-aligned gap with a broader thin connection supported by several references when both are available. Weigh votes, corridor and bridge coverage, remaining room and prior reinforcement together. Favor the clearest unaddressed deficit over geometric alignment alone. If support is weak or capacity is negligible, reconsider the target. Only gap and thin regions may receive material. A fringe is never a target.

## Material transfer

Choose transfer over direct reinforcement only if you can also identify a genuine surplus in an eligible island or fringe. Compare donor and receiver support and protect plausible alternative routes. Estimate the requested amount as the donor's removable mass times the fraction, capped by receiver room. Compare 0.02, 0.05 and 0.10 against that room. A large donor can saturate a small gap even at a low fraction. Avoid transfer if removal could disrupt a useful connection.

## Choose one action

Compare the most defensible single edit with leaving F intact. Explain the predicted benefit to yourself using only the observed weakness and what the edit would change. Weigh the potential for slower convergence, lost convergence or higher compliance. Select one action that fits this case. Keep F if the layout is coherent, competing diagnoses remain unresolved or no specific edit has a credible advantage.

## Protect the design

Never request endpoint scores, other trials or prior decisions. Do not impose an edit quota or a common direction on all cases. Use only the supplied region IDs and legal roles. Local reinforcement needs a valid receiver. Only transfer needs an explicit donor. A global change needs neither. Respect the physical checks even when an edit appears beneficial.

## Execution

Use only positive-capacity gap or thin targets and island or fringe donors with the indicated legal roles. Choose one action, using actual region IDs. Alpha scales logits, beta fills a fraction of remaining room and fraction refers to removable donor mass. The host enforces volume error at most 1e-8, bounds, protected density, existing connectivity and at most 3% movement. Invalid edits revert to F. Return exactly one JSON object and no other text. Allowed values are alpha in {0.98, 1.02}, beta in {0.04, 0.08, 0.12}, fraction in {0.02, 0.05, 0.10}. Example shapes below.

- {"action":"keep"}
- {"action":"global","alpha":0.98}
- {"action":"structure","target":"<id>","beta":0.08}
- {"action":"transfer","source":"<id>","target":"<id>","fraction":0.05}
