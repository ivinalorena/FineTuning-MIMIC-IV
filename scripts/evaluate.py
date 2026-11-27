import argparse
import gzip
import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed,
)

from experiment import MODEL_ID, MODEL_REVISION, ROOT, SEED, SYSTEM_PROMPT, model_snapshot


def generate_predictions(data_dir, pasta_adapter, pasta_final):
    cohort_path = data_dir / "coorte_icd10.jsonl.gz"
    manifesto = pd.read_csv(
        data_dir / f"manifesto_divisao_seed{SEED}.csv",
        usecols=["note_id", "subject_id", "particao"],
        dtype=str,
    )

    # Confere a divisão por paciente antes de contar as notas de teste.
    assert manifesto.notna().all().all(), "Há campos ausentes no manifesto."
    assert manifesto["note_id"].is_unique, "Há notas duplicadas no manifesto."
    assert set(manifesto["particao"]) == {"treino", "validacao", "teste"}
    assert manifesto.groupby("subject_id")["particao"].nunique().max() == 1, (
        "Há paciente em mais de uma partição."
    )

    teste = manifesto.loc[manifesto["particao"] == "teste"]
    print(f"Notas no teste: {len(teste)}")
    print(f"Pacientes no teste: {teste['subject_id'].nunique()}")

    pasta_final.mkdir(parents=True, exist_ok=True)
    arquivo_amostra = pasta_final / "amostra_teste.csv"

    amostra = (
        teste[["note_id", "subject_id"]]
        .sort_values("note_id")
        .sample(n=6000, replace=False, random_state=SEED)
        .sort_values("note_id")
        .reset_index(drop=True)
    )

    # A mesma nota recebe a mesma semente nos dois modelos.
    amostra["semente_geracao"] = SEED + amostra.index

    if arquivo_amostra.exists():
        salva = pd.read_csv(
            arquivo_amostra,
            dtype={"note_id": str, "subject_id": str},
        )
        pd.testing.assert_frame_equal(salva, amostra)
        print("Amostra existente conferida.")
    else:
        temporario = arquivo_amostra.with_suffix(".csv.tmp")
        amostra.to_csv(temporario, index=False)
        temporario.replace(arquivo_amostra)
        print("Amostra de teste salva.")

    print(f"Notas por modelo: {len(amostra)}")
    print(f"Pacientes representados: {amostra['subject_id'].nunique()}")
    print(f"Total de respostas previstas: {2 * len(amostra)}")
    print(f"Arquivo: {arquivo_amostra}")

    # O CSV salvo determina quais notas entram na avaliação e em que ordem.
    amostra_final = pd.read_csv(
        arquivo_amostra,
        dtype={"note_id": str, "subject_id": str, "semente_geracao": int},
    )
    assert len(amostra_final) == 6000 and amostra_final["note_id"].is_unique

    paciente_por_nota = amostra_final.set_index("note_id")["subject_id"].to_dict()
    arquivo_coorte = cohort_path
    textos = {}

    with gzip.open(arquivo_coorte, "rt", encoding="utf-8") as entrada:
        for linha in entrada:
            registro = json.loads(linha)
            note_id = str(registro["note_id"])

            if note_id not in paciente_por_nota:
                continue

            if note_id in textos:
                raise ValueError(f"Nota duplicada na coorte: {note_id}")
            if str(registro["subject_id"]) != paciente_por_nota[note_id]:
                raise ValueError(f"Paciente divergente na nota {note_id}")

            texto = registro["text"]
            if not isinstance(texto, str) or not texto.strip():
                raise ValueError(f"Nota sem texto: {note_id}")

            textos[note_id] = texto

    faltantes = set(paciente_por_nota) - set(textos)
    if faltantes:
        raise ValueError(f"{len(faltantes)} notas da amostra estão ausentes na coorte.")

    # O map preserva a ordem das linhas do CSV, mesmo que a coorte tenha outra ordem.
    notas_finais = amostra_final.copy()
    notas_finais["text"] = notas_finais["note_id"].map(textos)
    del textos

    print(f"Notas prontas para inferência: {len(notas_finais)}")
    print(f"Pacientes representados: {notas_finais['subject_id'].nunique()}")
    print(f"Colunas: {notas_finais.columns.tolist()}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(pasta_adapter),
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quantizacao = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        model_snapshot(),
        local_files_only=True,
        quantization_config=quantizacao,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    # Mesmo preparo numérico empregado na avaliação das 256 notas.
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)

    model = PeftModel.from_pretrained(
        base,
        str(pasta_adapter),
        is_trainable=False,
        local_files_only=True,
    )
    model.eval()
    model.config.use_cache = True

    print(f"Adaptador carregado de: {pasta_adapter}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM alocada: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB")

    LIMITE_ENTRADA = 3584

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    geracao = GenerationConfig(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        num_beams=1,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
    )


    def formatar_prompt(texto):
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


    # Mesma folga de 16 tokens usada na validação.
    limite_nota = LIMITE_ENTRADA - len(formatar_prompt("")) - 16


    def preparar_entrada(texto):
        tokens = tokenizer.encode(texto, add_special_tokens=False)
        limite = min(len(tokens), limite_nota)

        while limite > 0:
            ids = formatar_prompt(tokenizer.decode(tokens[:limite]))
            excesso = len(ids) - LIMITE_ENTRADA

            if excesso <= 0:
                return ids, limite < len(tokens)

            limite -= excesso

        raise ValueError("Não restou espaço para a nota.")


    # Confere o formato de uma entrada sem exibir o texto clínico.
    primeira = notas_finais.iloc[0]
    ids, truncada = preparar_entrada(primeira["text"])

    assert 0 < len(ids) <= LIMITE_ENTRADA
    assert int(primeira["semente_geracao"]) == SEED

    print(f"Tokens de entrada da primeira nota de teste: {len(ids)}")
    print(f"Nota truncada: {truncada}")
    print(f"Limite de geração: {geracao.max_new_tokens} tokens")
    print(f"Semente da primeira nota: {primeira['semente_geracao']}")

    def salvar_json(arquivo, dados):
        temporario = arquivo.with_suffix(".json.tmp")
        temporario.write_text(
            json.dumps(dados, ensure_ascii=False),
            encoding="utf-8",
        )
        temporario.replace(arquivo)


    # Registra qual amostra, adaptador e configuração produziram estas respostas.
    protocolo = {
        "modelo": MODEL_ID,
        "revisao": MODEL_REVISION,
        "amostra_sha256": hashlib.sha256(arquivo_amostra.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(
            (pasta_adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
        "prompt": SYSTEM_PROMPT,
        "enable_thinking": False,
        "limite_entrada": LIMITE_ENTRADA,
        "folga_tokens": 16,
        "truncamento": "preservar_inicio_da_nota",
        "geracao": geracao.to_dict(),
    }

    arquivo_protocolo = pasta_final / "protocolo.json"
    if arquivo_protocolo.exists():
        anterior = json.loads(arquivo_protocolo.read_text(encoding="utf-8"))
        if anterior != protocolo:
            raise ValueError("O protocolo atual diverge do salvo nesta pasta.")
    else:
        salvar_json(arquivo_protocolo, protocolo)

    versoes = ("original", "ajustado_10k")
    for versao in versoes:
        (pasta_final / versao).mkdir(exist_ok=True)

    eos = geracao.eos_token_id
    ids_eos = {eos} if isinstance(eos, int) else set(eos)

    model.eval()
    total_notas = len(notas_finais)
    contagens = {versao: 0 for versao in versoes}

    for indice, nota in enumerate(notas_finais.itertuples(index=False)):
        note_id = str(nota.note_id)
        semente = int(nota.semente_geracao)
        nome = f"{indice:04d}.json"
        pendentes = []

        for versao in versoes:
            arquivo = pasta_final / versao / nome
            if arquivo.exists():
                salvo = json.loads(arquivo.read_text(encoding="utf-8"))
                assert salvo["note_id"] == note_id, f"Nota divergente em {arquivo}"
                assert salvo["versao"] == versao, f"Versão divergente em {arquivo}"
                assert salvo["semente"] == semente, f"Semente divergente em {arquivo}"
                contagens[versao] += 1
            else:
                pendentes.append(versao)

        if not pendentes:
            continue

        ids, truncada = preparar_entrada(nota.text)
        entrada = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        mascara = torch.ones_like(entrada)

        for versao in pendentes:
            contexto = model.disable_adapter() if versao == "original" else nullcontext()
            set_seed(semente)

            with contexto, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                torch.cuda.synchronize()
                inicio = time.perf_counter()
                saida = model.generate(
                    input_ids=entrada,
                    attention_mask=mascara,
                    generation_config=geracao,
                )
                torch.cuda.synchronize()
                duracao = time.perf_counter() - inicio

            novos = saida[0, len(ids):].tolist()
            texto = tokenizer.decode(novos, skip_special_tokens=True)
            del saida

            try:
                objeto = json.loads(texto.strip())
                json_valido = True
            except json.JSONDecodeError:
                objeto = None
                json_valido = False

            lista_valida = isinstance(objeto, list) and all(
                isinstance(codigo, str) and bool(codigo.strip()) for codigo in objeto
            )

            registro = {
                "note_id": note_id,
                "versao": versao,
                "semente": semente,
                "resposta": texto,
                "tokens_gerados": novos,
                "n_tokens_gerados": len(novos),
                "n_tokens_entrada": len(ids),
                "nota_truncada": truncada,
                "json_valido": json_valido,
                "lista_valida": lista_valida,
                "lista_vazia": lista_valida and len(objeto) == 0,
                "terminou_com_eos": bool(novos and novos[-1] in ids_eos),
                "atingiu_limite": len(novos) >= geracao.max_new_tokens,
                "tempo_segundos": duracao,
            }

            salvar_json(pasta_final / versao / nome, registro)
            contagens[versao] += 1
            print(
                f"{indice + 1}/{total_notas} | {versao} | "
                f"{len(novos)} tokens | {duracao:.1f}s | resposta salva",
                flush=True,
            )

        del entrada, mascara

    assert all(n == 6000 for n in contagens.values())
    salvar_json(pasta_final / "concluido.json", {
        "notas": total_notas,
        "respostas_por_versao": contagens,
        "total_respostas": sum(contagens.values()),
    })
    print("Avaliação final concluída: 12.000 respostas.", flush=True)


def score_predictions(cohort_path, output_dir):
    amostra = pd.read_csv(
        output_dir / "amostra_teste.csv",
        dtype={"note_id": str, "subject_id": str, "semente_geracao": int},
    )
    assert len(amostra) == 6000 and amostra["note_id"].is_unique
    def normalizar(codigo):
        return codigo.strip().upper().replace(".", "")


    # 1. Recupera os códigos de referência das mesmas 6.000 notas.
    pacientes = amostra.set_index("note_id")["subject_id"].to_dict()
    referencias = {}

    with gzip.open(cohort_path, "rt", encoding="utf-8") as entrada:
        for linha in entrada:
            nota = json.loads(linha)
            note_id = str(nota["note_id"])
            if note_id in pacientes:
                assert note_id not in referencias, f"Nota duplicada na coorte: {note_id}"
                assert str(nota["subject_id"]) == pacientes[note_id]
                referencias[note_id] = {normalizar(c) for c in nota["codes"]}

    assert referencias.keys() == pacientes.keys(), "Há notas da amostra sem referência."

    ref_por_cid = Counter()
    for ouro in referencias.values():
        ref_por_cid.update(ouro)

    # 2. Aplica a mesma regra de pontuação usada na validação.
    resumos = []

    for versao in ("original", "ajustado_10k"):
        previstos_por_cid = Counter()
        acertos_por_cid = Counter()
        listas_validas = 0
        listas_vazias = 0
        atingiram_limite = 0
        tempos = []

        for indice, nota in enumerate(amostra.itertuples(index=False)):
            arquivo = output_dir / versao / f"{indice:04d}.json"
            r = json.loads(arquivo.read_text(encoding="utf-8"))

            assert r["note_id"] == nota.note_id, f"Nota divergente em {arquivo}"
            assert r["versao"] == versao, f"Modelo divergente em {arquivo}"
            assert r["semente"] == nota.semente_geracao, f"Semente divergente em {arquivo}"

            previstos = set()
            if r["lista_valida"]:
                lista = json.loads(r["resposta"])
                previstos = {normalizar(c) for c in lista}
                listas_validas += 1
                listas_vazias += int(len(lista) == 0)

            ouro = referencias[nota.note_id]
            previstos_por_cid.update(previstos)
            acertos_por_cid.update(ouro & previstos)
            atingiram_limite += int(r["atingiu_limite"])
            tempos.append(r["tempo_segundos"])

        acertos = acertos_por_cid.total()
        total_previsto = previstos_por_cid.total()
        total_referencia = ref_por_cid.total()

        # Universo do F1 macro: todos os CIDs presentes nas referências do teste.
        f1_macro = sum(
            2 * acertos_por_cid[cid] / (ref_por_cid[cid] + previstos_por_cid[cid])
            for cid in ref_por_cid
        ) / len(ref_por_cid)

        resumos.append({
            "modelo": versao,
            "notas": len(amostra),
            "listas_validas": listas_validas,
            "listas_validas_pct": 100 * listas_validas / len(amostra),
            "listas_vazias": listas_vazias,
            "atingiu_limite_pct": 100 * atingiram_limite / len(amostra),
            "acertos": acertos,
            "extras": total_previsto - acertos,
            "omitidos": total_referencia - acertos,
            "precisao_micro_pct": 100 * acertos / total_previsto if total_previsto else 0.0,
            "recall_micro_pct": 100 * acertos / total_referencia,
            "f1_micro_pct": 100 * 2 * acertos / (total_previsto + total_referencia),
            "f1_macro_pct": 100 * f1_macro,
            "cids_na_referencia": len(ref_por_cid),
            "cids_com_algum_acerto": len(acertos_por_cid),
            "latencia_mediana_s": pd.Series(tempos).median(),
            "horas_de_geracao": sum(tempos) / 3600,
        })

    resultado = pd.DataFrame(resumos).set_index("modelo")
    resultado.to_csv(output_dir / "resultado_final_6k.csv")
    return resultado


def main():
    parser = argparse.ArgumentParser(description="Avalia Qwen base e QLoRA na amostra de 6 mil notas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--adapter-dir", type=Path,
                        default=ROOT / "outputs" / "treinamento_10k_seed42" / "adapter_final")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs" / "avaliacao_final_6000_seed42")
    parser.add_argument("--score-only", action="store_true",
                        help="Recalcula as métricas a partir das respostas já geradas.")
    args = parser.parse_args()
    if not args.score_only:
        if not torch.cuda.is_available():
            raise RuntimeError("A geração requer uma GPU NVIDIA com CUDA.")
        generate_predictions(args.data_dir, args.adapter_dir, args.output_dir)
    result = score_predictions(args.data_dir / "coorte_icd10.jsonl.gz", args.output_dir)
    print(result.T.round(2).to_string())


if __name__ == "__main__":
    main()
