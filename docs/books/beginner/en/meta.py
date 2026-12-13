TITLE = "rustico — Architecture guide"
SUBTITLE = "Architecture guide for beginners"
DESC = "An LLM inference engine in Rust: how it is built, why, and how to read it<br>Qwen4-35B-A3B · CPU · CUDA · Vulkan"
TOC_TITLE = "Contents"
TOC = [('1','Before we start'),('2','Minimal theory: how an LLM generates text'),('3','The problem and the project map'),('4','GGUF and quantization'),('5','The tokenizer'),('6','The Qwen4 model: the blocks'),('7','The Backend trait and how it is verified'),('8','The compute engines: CPU and CUDA'),('9','Hybrid MoE offloading'),('10','KV cache, long contexts and the prefix cache'),('11','The engine: scheduler and sampler'),('12','Speculative decoding'),('13','Server, dashboard and router'),('14','The Vulkan backend (M12)'),('15','The working method and the results'),('16','Study path and glossary')]
