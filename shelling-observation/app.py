"""Solara visualization for Schelling. Run: solara run app.py"""

import os
import solara
from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle

from model import Schelling, SchellingScenario


def portrayal(agent):
    return AgentPortrayalStyle(
        x=agent.cell.coordinate[0], y=agent.cell.coordinate[1],
        color='#2563eb' if agent.type == 0 else '#ea580c',
        marker='o' if agent.happy else 'X',
        size=65 if agent.happy else 80,
    )


def status(model):
    return solara.Markdown(
        f'**Happy:** {model.happy}/{len(model.agents)} '
        f'({model.eval("ratio_happy"):.1%}) · '
        f'**Moves last step:** {model.moves_last_step}'
    )


parameters = {
    'rng': {'type': 'InputText', 'value': 42, 'label': 'Random Seed'},
    'width': 8,
    'height': 8,
    'density': Slider('Density', 0.5, 0.1, 0.95, 0.05),
    'minority_pc': Slider('Minority fraction', 0.5, 0.0, 1.0, 0.05),
    'homophily': Slider('Homophily', 0.4, 0.0, 1.0, 0.05),
    'radius': 1,
}

# Optional passive observation; off unless explicitly selected.
listener_mode = os.environ.get('OBSERVATION_LISTENER', 'off').lower()
if listener_mode == 'block':
    from llm_observer_src.silent_listener.silent_listenr import install_silent_listener
    install_silent_listener(Schelling)
elif listener_mode == 'continuous':
    from llm_observer_src.continuous_listener.conutinuous_silent_listener import install_continuous_silent_listener
    install_continuous_silent_listener(Schelling)
elif listener_mode != 'off':
    raise ValueError('OBSERVATION_LISTENER must be block, continuous, or off')


model = Schelling(scenario=SchellingScenario(rng=42))
renderer = SpaceRenderer(model, backend='matplotlib').setup_agents(portrayal).render()
plot = make_plot_component({'ratio_happy': 'tab:green'})
page = SolaraViz(model, renderer, components=[status, plot],
                 model_params=parameters, name='Schelling Observation')
page  # noqa: B018
