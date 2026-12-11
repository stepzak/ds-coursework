"""Local text inference in Colab or on a workstation; no inference server."""
import gc


def resolve_revision(model, revision=None):
    from huggingface_hub import HfApi
    return HfApi().model_info(model, revision=revision).sha


class HFTextBackend:
    def __init__(self):
        self.identity = None
        self.model = None
        self.tokenizer = None

    @staticmethod
    def key(conf):
        return (conf['model'], conf.get('revision'), conf.get('device', 'cuda'),
                conf.get('dtype', 'float16'))

    def is_loaded(self, conf):
        return self.model is not None and self.identity == self.key(conf)

    def unload(self):
        self.model = self.tokenizer = self.identity = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, conf):
        if self.is_loaded(conf):
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not conf.get('revision'):
            raise RuntimeError('Resolve the Hugging Face model revision before inference.')
        device = conf.get('device', 'cuda')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Для движка hf включите GPU в Colab или задайте device="cpu".')
        if device == 'cpu':
            dtype = torch.float32
        else:
            dtype = getattr(torch, conf.get('dtype', 'float16'))
        self.unload()
        tokenizer = AutoTokenizer.from_pretrained(conf['model'], revision=conf['revision'])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            conf['model'], revision=conf['revision'], torch_dtype=dtype,
            low_cpu_mem_usage=True, device_map={'': device},
        )
        model.eval()
        self.model, self.tokenizer, self.identity = model, tokenizer, self.key(conf)

    def generate(self, conf, prompt, seed):
        import torch
        from transformers import set_seed
        self.load(conf)
        messages = [{'role': 'user', 'content': prompt}]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors='pt')
        length = inputs.input_ids.shape[1]
        if length > conf.get('max_input_tokens', 1024):
            raise ValueError(f'Prompt too long: {length} tokens; refusing silent truncation')
        inputs = inputs.to(self.model.device)
        extra = conf.get('extra', {})
        temperature = float(extra.get('temperature', 0.7))
        options = dict(max_new_tokens=int(conf.get('max_tokens', 192)),
                       do_sample=temperature > 0, pad_token_id=self.tokenizer.pad_token_id,
                       use_cache=True)
        if temperature > 0:
            options.update(temperature=temperature, top_p=float(extra.get('top_p', 0.95)))
        set_seed(int(seed))
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        return self.tokenizer.decode(output[0, length:], skip_special_tokens=True)
