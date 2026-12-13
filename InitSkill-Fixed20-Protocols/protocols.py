"""Online policies shared by training, validation and test."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    count: int
    sequential: bool
    probe: int | None
    guidance: str

    @property
    def feedback(self):
        return self.sequential and self.count > 1


POLICIES = {
    'P1': Policy(3, True, 30, 'Return one recipe per round. The first chooses a layout autonomously. '
                 'Later candidates can use earlier recipes and only the 30-step feedback actually supplied.'),
    'P2': Policy(1, False, None, 'Return one autonomous initial recipe for direct OC optimization.'),
    'P3': Policy(3, False, 30, 'Return three distinct initial recipes in one response. '
                 'The program will measure each at step 30 and select the smallest valid compliance.'),
    'P4': Policy(3, False, 0, 'Return three distinct initial recipes in one response. '
                 'The program will use only one initial FE per distinct layout to screen by C0.'),
    'P5': Policy(3, True, 0, 'Return one recipe per round. The first chooses a layout autonomously. '
                 'Later candidates only see the supplied initial FE and its spatial summaries, with zero OC updates.'),
}


def generation_prompt(interface, policy):
    # The schema is shared; replace the old hard-coded sequential role text.
    return (interface.split('Candidate 2 proposes', 1)[0] + '\n'
            + policy.guidance + '\nThe current protocol controls candidate count and feedback availability.\nReturn exactly the number of recipes requested in the JSON candidates array.')


def template_for(text, policy):
    title, body = text.split('## Reference selection', 1)
    title = title.rstrip() + '\n\n' + policy.guidance + '\n\n'
    if policy.count == 1:
        body = body.replace('Use for candidates 1, 2, and 3.', 'Use for the single proposal.')
    prefix, feedback = body.split('## Feedback-based revision', 1)
    if not policy.feedback:
        feedback = '\n\nUse the current case and references to propose the requested initial layout(s).\n\n{{feedback_rules}}\n'
    elif policy.probe == 0:
        feedback = ('\n\nUse only initial C0, density0, initial energy and sensitivity supplied for earlier '
                    'candidates. Compare the visible load entries and support connections. Submit a new '
                    'iteration-0 recipe.\n\n{{feedback_rules}}\n')
    return title + '## Reference selection' + prefix + '## Feedback-based revision' + feedback
