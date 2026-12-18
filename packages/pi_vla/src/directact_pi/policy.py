import dataclasses
import numpy as np
from directact_pi.factory import load_model
@dataclasses.dataclass(frozen=True)
class ActionFP32:
    def __call__(self,data):
        return {**data,'actions':np.asarray(data['actions'],np.float32)}
def load(recipe,checkpoint,*,stats_path,tokenizer_path):
    import jax
    from openpi import transforms
    from openpi.models import tokenizer
    from openpi.policies import policy,libero_policy
    from openpi.shared import normalize
    model,cfg=load_model(recipe,checkpoint)
    stats=normalize.load(stats_path)
    return policy.Policy(model,rng=jax.random.key(0),transforms=[libero_policy.LiberoInputs(cfg.model_type),transforms.Normalize(stats,use_quantiles=True),transforms.ResizeImages(224,224),transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(200,model_path=tokenizer_path),discrete_state_input=False)],output_transforms=[ActionFP32(),transforms.Unnormalize(stats,use_quantiles=True),libero_policy.LiberoOutputs()],sample_kwargs={'num_steps':recipe['inference_steps']})
