"""Solara interface. Run from this directory: solara run app.py"""

import os

from matplotlib.markers import MarkerStyle
from mesa.visualization import Slider, SolaraViz, SpaceRenderer
from mesa.visualization.components import AgentPortrayalStyle

from model import BoidFlockers, BoidsScenario

MARKERS = {}
for angle in range(0, 360, 10):
    marker = MarkerStyle(10)
    marker._transform = marker.get_transform().rotate_deg(angle)
    MARKERS[angle] = marker


def portrayal(agent):
    angle = round(agent.angle / 10) * 10 % 360
    return AgentPortrayalStyle(
        color='green' if len(agent.neighbors) >= 2 else 'red',
        marker=MARKERS[angle], size=20,
    )


parameters = {
    'rng': {'type': 'InputText', 'value': 42, 'label': 'Random Seed'},
    'population_size': Slider('Number of boids', 20, 5, 200, 5),
    'width': 100,
    'height': 100,
    'speed': Slider('Speed', 1, 1, 10, 1),
    'vision': Slider('Vision', 12, 1, 50, 1),
    'separation': Slider('Minimum separation', 4, 0, 20, 1),
}

# Optional passive observation; off unless explicitly selected.
listener_mode = os.environ.get('OBSERVATION_LISTENER', 'off').lower()
if listener_mode == 'block':
    from llm_observer_src.silent_listener.silent_listenr import install_silent_listener
    install_silent_listener(BoidFlockers)
elif listener_mode == 'continuous':
    from llm_observer_src.continuous_listener.conutinuous_silent_listener import install_continuous_silent_listener
    install_continuous_silent_listener(BoidFlockers)
elif listener_mode != 'off':
    raise ValueError('OBSERVATION_LISTENER must be block, continuous, or off')


model = BoidFlockers(scenario=BoidsScenario(rng=42))
renderer = SpaceRenderer(model, backend='matplotlib').setup_agents(portrayal).render()
page = SolaraViz(model, renderer, model_params=parameters, name='Boids Observation')
page  # noqa: B018
