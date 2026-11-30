# Codificação automática ICD-10-CM com Qwen3-4B e QLoRA

Trabalho final de disciplina CKP9017 - MODELOS DE LINGUAGEM DE GRANDE ESCALA.

## Introdução

Uma nota de alta pode corresponder a vários diagnósticos ICD-10-CM.
A codificação automática a partir do texto clínico pode apoiar essa tarefa multirrótulo.
O projeto associa diagnósticos do MIMIC-IV v3.1 [1] às notas de alta do MIMIC-IV-Note v2.2 [2]
e avalia o Qwen3-4B [3] em modo de resposta direta.

## Objetivo

Avaliar o efeito do ajuste com QLoRA no desempenho do Qwen3-4B para identificar, a partir das notas de alta do MIMIC-IV, os códigos de diagnóstico ICD-10-CM registrados em cada internação.

## Pergunta de pesquisa

Em comparação com o Qwen3-4B original, em que medida o ajuste com QLoRA melhora a capacidade do modelo de gerar listas válidas e recuperar os códigos de diagnóstico registrados?

## Grupo

- Gustavo de Oliveira Moraes
- Ivina Lorena Oliveira Moura
- Jean Carlos Martins da Silva Magalhães

## Resultados

Teste com 6.000 notas de 4.008 pacientes. Os deltas em pontos percentuais usam os valores antes do arredondamento.

| Métrica | Baseline · Qwen3-4B | Nosso · QLoRA 10 mil | Δ (p.p.) |
| --- | ---: | ---: | ---: |
| Precisão micro | 2,42% | 29,69% | +27,27 |
| Recall micro | 0,26% | 31,36% | +31,10 |
| F1 micro | 0,47% | 30,50% | +30,03 |
| F1 macro | 0,05% | 2,83% | +2,77 |
| Listas JSON válidas | 13,27% | 98,73% | +85,47 |

## Diagrama da implementação

[Abrir o diagrama em PNG](docs/diagram.png)

```mermaid
flowchart TD
    subgraph Data["Data"]
        A["MIMIC-IV · PhysioNet credenciado"]
        B["Diagnósticos ICD-10-CM"]
        N["MIMIC-IV-Note · notas de alta"]
        C["Junção por internação"]
        D["Divisão aleatória por paciente"]
        E["Checagem de vazamento"]
        A --> B --> C --> D --> E
        N --> C
    end
    subgraph Train["Train"]
        F["Amostra de 10.000 notas"]
        G["Qwen3-4B"]
        H["QLoRA r=8 · NF4 4-bit"]
        V["Validação em 256 notas"]
        F --> H
        G --> H
        H --> V
    end
    subgraph Eval["Eval"]
        I["Amostra de 6.000 notas"]
        J["Geração com dois modelos"]
        K["Métricas automáticas"]
        I --> J --> K
    end
    subgraph Output["Output"]
        L["Adaptador ajustado"]
        M["Relatório de métricas"]
    end
    E --> F
    E --> I
    E --> V
    H --> L
    H --> J
    G --> J
    K --> M
```

## Como reproduzir

```bash
# Python 3.12 e GPU NVIDIA com CUDA/BF16. Acesso credenciado ao PhysioNet sob DUA.
# Dados em data/MIMIC/mimiciv/3.1/hosp/diagnoses_icd.csv.gz
# e data/MIMIC/mimic-iv-note/2.2/note/discharge.csv.gz.
python3.12 -m pip install -r requirements.txt
python3.12 scripts/prepare_data.py
python3.12 scripts/train.py
python3.12 scripts/evaluate.py
```

## Referências

1. Johnson et al. (2024). MIMIC-IV v3.1. [PhysioNet](https://physionet.org/content/mimiciv/3.1/)
2. Johnson et al. (2023). MIMIC-IV-Note v2.2. [PhysioNet](https://physionet.org/content/mimic-iv-note/2.2/)
3. Qwen Team. Qwen3-4B, revisão `1cfa9a7`. [Hugging Face](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
