import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
    TrainerCallback, TrainingArguments, set_seed,
)

from experiment import MODEL_ID, MODEL_REVISION, ROOT, SEED, SYSTEM_PROMPT, model_snapshot


MAX_TOKENS = 4096
BLOCK_SIZE = 250


def montar_prompt(tokenizer, texto):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": texto},
        ],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def preparar_exemplo(tokenizer, linha):
    resposta = json.dumps(sorted(set(linha.codes)))

    alvo = tokenizer.encode(
        resposta,
        add_special_tokens=False,
    ) + [tokenizer.eos_token_id]

    nota = tokenizer.encode(
        linha.text,
        add_special_tokens=False,
    )

    limite = MAX_TOKENS - len(montar_prompt(tokenizer, "")) - len(alvo) - 16

    if limite <= 0:
        raise ValueError("As instruções e a resposta excedem o contexto.")

    while True:
        entrada = montar_prompt(tokenizer, tokenizer.decode(nota[:limite]))
        excesso = len(entrada) + len(alvo) - MAX_TOKENS

        if excesso <= 0:
            break

        limite -= excesso

        if limite <= 0:
            raise ValueError("Não restou espaço para a nota.")

    return {
        "note_id": str(linha.note_id),
        "input_ids": entrada + alvo,
        "labels": [-100] * len(entrada) + alvo,
        "tokens_nota_original": len(nota),
        "tokens_nota_mantidos": min(len(nota), limite),
    }


def select_notes(manifest):
    train = manifest.loc[manifest["particao"].eq("treino"), "note_id"].sort_values()
    validation = manifest.loc[
        manifest["particao"].eq("validacao"), "note_id"
    ].sort_values()
    pilot = train.sample(n=2_000, random_state=SEED)
    additional = train.loc[~train.isin(pilot)].sample(n=8_000, random_state=SEED)
    validation = validation.sample(n=256, random_state=SEED).sort_values()
    selection = pd.concat(
        [pilot.to_frame().assign(origem="piloto"),
         additional.to_frame().assign(origem="ampliacao")],
        ignore_index=True,
    )
    assert manifest["note_id"].is_unique and selection["note_id"].is_unique
    assert set(selection["note_id"]).isdisjoint(validation)
    return selection, validation


def tokenize_blocks(tokenizer, directory, partition, notes, config):
    directory.mkdir(parents=True, exist_ok=True)
    examples = []
    for offset in range(0, len(notes), BLOCK_SIZE):
        batch = notes[offset:offset + BLOCK_SIZE]
        path = directory / f"{partition}_{offset // BLOCK_SIZE:03d}.json.gz"
        # As assinaturas dos blocos de treino seguem o formato da execução original.
        signature = hashlib.sha256("".join(batch).encode("utf-8")).hexdigest()
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as reader:
                saved = json.load(reader)
            if (saved["assinatura"] != signature or saved["configuracao"] != config
                    or len(saved["exemplos"]) != len(batch)):
                raise ValueError(f"Bloco incompatível com a execução atual: {path}")
        else:
            saved = {
                "assinatura": signature,
                "configuracao": config,
                "exemplos": [
                    preparar_exemplo(tokenizer, SimpleNamespace(**json.loads(note)))
                    for note in batch
                ],
            }
            tmp = path.with_suffix(".gz.tmp")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as target:
                json.dump(saved, target, ensure_ascii=False, separators=(",", ":"))
            tmp.replace(path)

        for item in saved["exemplos"]:
            ids, labels = item["input_ids"], item["labels"]
            assert 0 < len(ids) == len(labels) <= MAX_TOKENS
            examples.append({
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })
        print(f"{path.name} | {len(examples)}/{len(notes)}", flush=True)

    return examples


def prepare_datasets(data_dir, output_dir, tokenizer):
    manifest = pd.read_csv(data_dir / f"manifesto_divisao_seed{SEED}.csv", dtype=str)
    selection, validation_ids = select_notes(manifest)
    train_ids = set(selection["note_id"])
    validation_set = set(validation_ids)
    train, validation = {}, {}
    with gzip.open(data_dir / "coorte_icd10.jsonl.gz", "rt", encoding="utf-8") as reader:
        for line in reader:
            note = json.loads(line)
            note_id = note["note_id"]
            if note_id in train_ids:
                assert note_id not in train
                assert note["text"].strip() and note["codes"]
                note["particao"] = "treino"
                train[note_id] = json.dumps(note, ensure_ascii=False) + "\n"
            elif note_id in validation_set:
                assert note_id not in validation
                assert note["text"].strip() and note["codes"]
                validation[note_id] = line

    assert train.keys() == train_ids and validation.keys() == validation_set
    config = {
        "modelo": MODEL_ID,
        "revisao": MODEL_REVISION,
        "prompt": SYSTEM_PROMPT,
        "max_tokens": MAX_TOKENS,
        "truncamento": "inicio_da_nota",
        "folga_tokens": 16,
        "resposta": "codigos_unicos_ordenados_json_com_eos",
        "eos_token_id": tokenizer.eos_token_id,
    }
    tokens = output_dir / "tokens"
    return (
        tokenize_blocks(tokenizer, tokens, "treino", list(train.values()), config),
        tokenize_blocks(tokenizer, tokens, "validacao", [validation[i] for i in validation_ids], config),
    )


def montar_lote(exemplos):
    if len(exemplos) != 1:
        raise ValueError(f"Esperada 1 nota por lote. Recebidas: {len(exemplos)}.")

    exemplo = exemplos[0]
    input_ids = exemplo["input_ids"].unsqueeze(0)
    labels = exemplo["labels"].unsqueeze(0)

    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }



class TrainerCodigos(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # A loss é a média dos tokens da resposta de uma nota.
        # O Trainer cuida da escala durante a acumulação de gradientes.
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        labels = inputs["labels"]

        if labels.shape[0] != 1:
            raise ValueError("TrainerCodigos espera uma nota por lote.")

        n_alvo = int(labels[0].ne(-100).sum().item())
        if not 0 < n_alvo < labels.shape[1]:
            raise ValueError("A nota precisa conter prompt e resposta.")

        saida = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            logits_to_keep=n_alvo + 1,
            use_cache=False,
        )

        logits = saida.logits[0, :-1, :].float()
        alvos = labels[0, -n_alvo:]
        loss = F.cross_entropy(logits, alvos)

        if return_outputs:
            return loss, saida
        return loss



class MarcarCheckpointConcluido(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        pasta = Path(args.output_dir) / f"checkpoint-{state.global_step}"

        arquivos_esperados = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
            "rng_state.pth",
        ]

        faltantes = [nome for nome in arquivos_esperados if not (pasta / nome).is_file()]
        if faltantes:
            raise RuntimeError(
                f"Checkpoint {state.global_step} incompleto. Faltam: {faltantes}"
            )

        temporario = pasta / "concluido.json.tmp"
        temporario.write_text(
            json.dumps({"global_step": state.global_step}),
            encoding="utf-8",
        )
        temporario.replace(pasta / "concluido.json")
        print(f"Checkpoint {state.global_step} concluído.", flush=True)



def main():
    parser = argparse.ArgumentParser(description="Treina o adaptador QLoRA com 10 mil notas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "treinamento_10k_seed42")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("O treino requer uma GPU NVIDIA com CUDA.")

    pasta_10k = args.output_dir
    pasta_checkpoints = pasta_10k / "checkpoints"
    caminho_qwen = model_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(caminho_qwen, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset_treino, dataset_validacao = prepare_datasets(args.data_dir, pasta_10k, tokenizer)

    livre, total = torch.cuda.mem_get_info(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM livre antes da carga: {livre / 1024**3:.2f} de {total / 1024**3:.2f} GiB")

    quantizacao = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    modelo_base = AutoModelForCausalLM.from_pretrained(
        str(caminho_qwen),
        local_files_only=True,
        quantization_config=quantizacao,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    modelo_base.config.use_cache = False
    print("Qwen base carregado.")

    modelo_base = prepare_model_for_kbit_training(
        modelo_base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    config_lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
    )

    set_seed(SEED)
    model = get_peft_model(modelo_base, config_lora)
    model.train()

    model.print_trainable_parameters()
    print(f"VRAM alocada: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB")

    for nome, dataset in [("treino", dataset_treino), ("validação", dataset_validacao)]:
        lote = montar_lote([dataset[0]])
        ids = lote["input_ids"][0]
        labels = lote["labels"][0]

        n_alvo = int(labels.ne(-100).sum().item())
        assert 0 < n_alvo < len(ids), f"{nome}: tamanho da resposta inválido."
        assert labels[:-n_alvo].eq(-100).all().item(), f"{nome}: prompt sem máscara."
        assert torch.equal(labels[-n_alvo:], ids[-n_alvo:]), f"{nome}: resposta desalinhada."
        assert labels[-1].item() == tokenizer.eos_token_id, f"{nome}: resposta sem EOS."

        print(
            f"{nome} | formato do lote: {tuple(lote['input_ids'].shape)} | "
            f"tokens do prompt: {len(ids) - n_alvo} | "
            f"tokens da resposta com EOS: {n_alvo}"
        )

    argumentos = TrainingArguments(
        output_dir=str(pasta_checkpoints),

        # Uma época, com 10 notas por atualização na GPU do projeto.
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=10,

        # Otimização do adaptador.
        learning_rate=1e-4,
        lr_scheduler_type="linear",
        warmup_steps=10,
        optim="adamw_torch",
        max_grad_norm=1.0,
        bf16=True,

        # Avaliação da loss nas mesmas 256 notas do piloto.
        eval_strategy="steps",
        eval_steps=50,
        prediction_loss_only=True,

        # Checkpoints para retomar o treino.
        save_strategy="steps",
        save_steps=10,
        save_total_limit=3,
        save_only_model=False,

        # Registro e reprodutibilidade.
        logging_strategy="steps",
        logging_steps=10,
        seed=SEED,
        data_seed=SEED,
        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = TrainerCodigos(
        model=model,
        args=argumentos,
        train_dataset=dataset_treino,
        eval_dataset=dataset_validacao,
        data_collator=montar_lote,
        processing_class=tokenizer,
        callbacks=[MarcarCheckpointConcluido()],
    )

    print(f"Treinador preparado para {len(trainer.train_dataset)} notas de treino.")
    print(f"Validação: {len(trainer.eval_dataset)} notas.")

    passo_final = 1000
    arquivos_retomada = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pth",
    )

    # Procura somente na pasta do experimento de 10 mil notas.
    checkpoints_validos = {}
    for marcador in pasta_checkpoints.glob("checkpoint-*/concluido.json"):
        pasta = marcador.parent
        passo = json.loads(marcador.read_text(encoding="utf-8"))["global_step"]

        if pasta.name == f"checkpoint-{passo}" and all(
            (pasta / nome).is_file() for nome in arquivos_retomada
        ):
            checkpoints_validos[passo] = pasta

    ultimo_passo = max(checkpoints_validos, default=0)

    if ultimo_passo < passo_final:
        checkpoint = checkpoints_validos.get(ultimo_passo)

        if checkpoint is None:
            print("Iniciando o treino de 10 mil notas.", flush=True)
        else:
            print(f"Retomando de {checkpoint.name}.", flush=True)

        trainer.train(
            resume_from_checkpoint=str(checkpoint) if checkpoint else None
        )

    # Exporta os pesos do checkpoint final, inclusive se o treino já terminou
    # e a execução anterior foi interrompida durante a exportação.
    checkpoint_final = pasta_checkpoints / f"checkpoint-{passo_final}"
    if not (checkpoint_final / "concluido.json").is_file():
        raise RuntimeError(f"O checkpoint final ainda não está concluído: {checkpoint_final}")

    pasta_adapter_final = pasta_10k / "adapter_final"
    pasta_adapter_final.mkdir(parents=True, exist_ok=True)

    for nome in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(checkpoint_final / nome, pasta_adapter_final / nome)

    tokenizer.save_pretrained(pasta_adapter_final)

    estado = json.loads((checkpoint_final / "trainer_state.json").read_text(encoding="utf-8"))
    print(f"Treino concluído no passo {estado['global_step']}.", flush=True)
    print(f"Adaptador final: {pasta_adapter_final}", flush=True)

    for registro in reversed(estado["log_history"]):
        if "eval_loss" in registro:
            print(f"Última loss de validação: {registro['eval_loss']:.6f}", flush=True)
            break


if __name__ == "__main__":
    main()
