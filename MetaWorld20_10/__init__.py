from gymnasium.envs.registration import register
import gymnasium as gym

register(
    id='MetaWorld20-10-1st',
    entry_point='MetaWorld20_10.env:StepBasedContinualEnv', 
    kwargs={'task_names': [
    'handle-pull-side-v3', 'peg-unplug-side-v3', 'coffee-push-v3', 
    'soccer-v3', 'drawer-close-v3', 'reach-wall-v3', 
    'plate-slide-back-v3', 'window-open-v3', 'plate-slide-side-v3', 
    'plate-slide-back-side-v3'
], 'steps_per_task': 1000000 } )

register(
    id='MetaWorld20-10-2nd', 
    entry_point='MetaWorld20_10.env:StepBasedContinualEnv', 
    kwargs={
        'task_names': [
            'window-close-v3','window-open-v3','hand-insert-v3',
            'door-lock-v3','reach-v3','button-press-v3',
            'sweep-into-v3','coffee-button-v3','door-close-v3', 
            'push-v3'
        ], 'steps_per_task': 1000000 
    }
)