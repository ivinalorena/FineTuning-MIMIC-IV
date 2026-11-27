# Codificação automática de diagnósticos ICD-10-CM com Qwen3-4B e QLoRA

**Situação em 27/11/2026.** Na validação com 256 notas, o F1 micro passou de 14,22% com o adaptador de 2 mil notas para 31,08% com o de 10 mil. No teste reservado com 6.000 notas de 4.008 pacientes, o Qwen original obteve **0,47% de F1 micro** e o adaptador de 10 mil obteve **30,50%**, ganho de **30,03 pontos percentuais**.

## Objetivo e construção da coorte

O objetivo é gerar, a partir do texto de uma nota de alta hospitalar, uma lista dos códigos de diagnóstico ICD-10-CM registrados para aquela internação. A tarefa é multirrótulo, pois uma internação pode receber vários códigos. A coorte reúne as internações para as quais há tanto uma nota de alta quanto diagnósticos de referência.

| Identificador | O que identifica | Papel no projeto |
|---|---|---|
| `subject_id` | Um paciente ao longo de suas internações | Agrupar todas as notas da mesma pessoa na divisão dos dados |
| `hadm_id` | Uma internação hospitalar | Associar os diagnósticos daquela internação à nota de alta correspondente |
| `note_id` | Uma nota específica | Identificar os exemplos nos arquivos de treino e comparar as respostas dos modelos nota a nota |

1. Na tabela `diagnoses_icd` do MIMIC-IV v3.1, foram selecionados os registros com `icd_version = 10`. Os códigos distintos foram agrupados por internação. Foram identificadas **254.377 internações** com pelo menos um diagnóstico ICD-10-CM.
2. Os diagnósticos agrupados foram associados às notas de alta do MIMIC-IV-Note v2.2 no nível da internação. Das 254.377 internações, **122.288 (48,07%)** tinham nota correspondente.
3. Na coorte resultante havia **uma nota por internação**, **65.665 pacientes distintos** e **16.155 códigos de diagnóstico distintos**. Cada exemplo reuniu `subject_id`, `hadm_id`, `note_id`, o texto e a lista de códigos.

Um paciente com duas internações contribui com duas notas e duas listas de diagnósticos. O `hadm_id` determina quais códigos acompanham cada nota. O `subject_id` assegura que as duas notas sejam destinadas à mesma partição.

## Divisão e desenho dos experimentos

A divisão aleatória foi realizada por paciente, com proporções-alvo de **80% para treino, 10% para validação e 10% para teste**, usando a semente 42. Foi conferido que cada paciente pertencia a uma única partição. O manifesto registrou a atribuição das notas. O projeto adotou uma divisão própria por paciente, sem estratificação multirrótulo.

| Condição | Piloto | Treino ampliado |
|---|---:|---:|
| Notas de treino | 2.000 | 10.000, incluindo as 2.000 do piloto e 8.000 adicionais |
| Notas de validação | 256 | As mesmas 256 |
| Inicialização | Qwen base e adaptador novo | Mesmo Qwen base e outro adaptador novo |
| Épocas | 1 | 1 |
| Atualizações do otimizador | 200 | 1.000 |
| Checkpoint avaliado | 200 | 1.000 |

O treino ampliado reuniu 8.796 pacientes. Como ambos os experimentos percorreram seus dados por uma época, o aumento do volume de treino veio acompanhado de mais atualizações do otimizador.

## Configuração do treinamento

| Componente | Configuração |
|---|---|
| Modelo | `Qwen/Qwen3-4B`, revisão `1cfa9a7208912126459214e8b04321603b3df60c` |
| Ambiente | Python 3.12, PyTorch 2.15.0, Transformers, PEFT, bitsandbytes e Accelerate. Uma NVIDIA GeForce RTX 3060 de 12 GB |
| Quantização | Base congelada em 4 bits, NF4, dupla quantização e cálculo em BF16 |
| Adaptador LoRA | `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `target_modules="all-linear"`, `bias="none"`, tarefa `CAUSAL_LM` |
| Parâmetros treináveis | 16.515.072 de 4.038.983.168 reportados pelo PEFT (0,4089%) |
| Memória | Atenção SDPA, gradient checkpointing com `use_reentrant=False` e `use_cache=False` no treino. Os 3,28 GiB medidos após carregar o modelo correspondem à alocação inicial |
| Otimização | AdamW, taxa de aprendizado de 0,0001, agendamento linear, 10 atualizações de aquecimento e norma máxima do gradiente de 1,0 |
| Lote | Uma nota por vez na GPU. Acumulação de gradientes de 10 notas por atualização |
| Acompanhamento | Loss de validação a cada 50 atualizações. Checkpoint a cada 10 atualizações, com retenção dos três mais recentes |
| Retomada | Adaptador, estados do otimizador, agendador, treinador e gerador aleatório. O marcador `concluido.json` identificou checkpoints prontos para retomada |

### Entrada, resposta e função de perda

O prompt de sistema utilizado no treino e na avaliação foi:

```text
Assign ICD-10-CM diagnosis codes to the discharge summary. Return only a JSON array of codes without decimal points.
```

O texto da nota foi passado na mensagem de usuário, com `enable_thinking=False`. No treino, o alvo foi construído com `json.dumps(sorted(set(codes)))`, seguido de EOS. Isso produziu uma lista de códigos únicos em ordem alfabética, sem pontos decimais.

O exemplo completo podia ocupar até **4.096 tokens**. A preparação reservava espaço para a resposta inteira e uma folga de 16 tokens. Quando necessário, o corte preservava o início da nota. A entropia cruzada foi calculada sobre os tokens da resposta e o EOS. As posições do prompt receberam `-100` nos rótulos. Para reduzir o uso de VRAM, o treinador solicitou apenas os logits do trecho final necessário para prever a resposta (`logits_to_keep=n_alvo+1`).

## Protocolo de avaliação

Na primeira avaliação com geração gulosa, o adaptador de 2 mil produziu listas válidas em **14,06%** das 256 notas. A inspeção identificou sequências repetitivas e enumerações de códigos até o limite de saída. Em oito notas fixas, mudar para amostragem elevou o número de listas válidas desse adaptador de **0 para 6**. A comparação dos três modelos abaixo usa amostragem nas mesmas 256 notas.

- **Geração.** Até 3.584 tokens de entrada e 512 novos tokens, `temperature=0.7`, `top_p=0.8`, `top_k=20`, um feixe e `enable_thinking=False`. Os modelos recebem a mesma entrada e a mesma semente por nota (`42 + índice`).
- **Pontuação.** A avaliação compara os conjuntos previsto e de referência por internação, normalizando maiúsculas, pontos e espaços externos. Uma resposta inválida entrega zero predições. Todos os códigos de referência daquela nota continuam no cálculo do recall. Uma lista vazia é válida no formato e também entrega zero predições.
- **Métricas.** Precisão, recall e F1 micro agregam ocorrências de códigos por nota. O F1 macro atribui o mesmo peso a cada CID presente nas referências da partição avaliada.
- **Escolha do modo de resposta.** O modo direto reproduz a condição de treino e validação. Em outra tarefa de codificação, com diagnósticos oncológicos alemães, Lenz et al. observaram que ativar o modo *thinking* aumentou a latência sem melhorar a acurácia do código exato. O efeito dessa ativação no adaptador do presente projeto não foi medido. [Lenz et al., seções 3.4 e 4.3](https://arxiv.org/abs/2510.13624)

## Resultados nas 256 notas de validação

| Métrica | Qwen original | QLoRA 2 mil | QLoRA 10 mil |
|---|---:|---:|---:|
| Loss de validação ao final do treino | — | 0,86654 | 0,58995 |
| Listas válidas | 36 (14,06%) | 212 (82,81%) | 253 (98,83%) |
| Códigos corretos | 13 | 560 | 1.195 |
| Códigos extras | 436 | 3.617 | 2.798 |
| Códigos omitidos | 3.684 | 3.137 | 2.502 |
| Precisão micro | 2,90% | 13,41% | 29,93% |
| Recall micro | 0,35% | 15,15% | 32,32% |
| **F1 micro** | **0,63%** | **14,22%** | **31,08%** |
| **F1 macro** | **0,07%** | **2,13%** | **9,28%** |
| CIDs distintos com pelo menos um acerto | 8 de 1.162 | 94 de 1.162 | 233 de 1.162 |

Havia **3.697 ocorrências de referência**, correspondentes a **1.162 CIDs distintos**. Ao passar de 2 mil para 10 mil notas, o F1 micro aumentou **16,86 pontos percentuais**. Foram **635 acertos adicionais e 819 previsões extras a menos**.

Nas **211 notas** em que os dois adaptadores geraram listas válidas, o total de acertos passou de 560 para 975, um ganho de **415**. Outros **220 acertos** vieram de 42 notas nas quais somente o adaptador de 10 mil gerou uma lista válida. Das três notas restantes, duas tiveram respostas inválidas nas duas versões e uma passou de válida para inválida, sem acerto em nenhuma delas.

### Onde houve ganho de recall

A tabela considera as 211 notas com listas válidas nas duas versões. As faixas foram fixadas pela frequência de cada CID nas 2.000 notas do piloto. Cada referência é uma ocorrência de um CID em uma internação.

| Notas de treino do piloto com o CID | Referências | Acertos 2 mil | Acertos 10 mil | Recall 2 mil | Recall 10 mil |
|---|---:|---:|---:|---:|---:|
| 0 | 141 | 0 | 1 | 0,00% | 0,71% |
| 1–4 | 309 | 1 | 5 | 0,32% | 1,62% |
| 5–9 | 221 | 3 | 15 | 1,36% | 6,79% |
| 10 ou mais | 2.216 | 556 | 954 | 25,09% | 43,05% |

A faixa de 10 ou mais notas respondeu por **398 dos 415 acertos adicionais (95,9%)**. Entre os 137 CIDs distintos ausentes do piloto e presentes nas referências desse subconjunto, 91 passaram a aparecer no treino ampliado. Esses 91 CIDs representavam 95 ocorrências na validação, das quais uma foi recuperada. Assim, ampliar o treino melhorou a cobertura do vocabulário, mas a recuperação dos códigos raros continua sendo uma limitação.

## Resultados finais na amostra de teste

A partição de teste contém **12.169 notas de 6.567 pacientes**. A avaliação de toda a partição com os dois modelos foi estimada em 105 horas. Dado o prazo máximo de 72 horas, foi sorteada, sem reposição e com semente 42, uma amostra fixa de **6.000 notas de 4.008 pacientes**. O sorteio antecedeu a avaliação das previsões.

O Qwen original e o adaptador do passo 1.000 produziram **12.000 respostas**, seguindo o protocolo de geração e pontuação da validação. A geração somou **50,61 horas** na RTX 3060.

| Métrica de teste | Qwen original | QLoRA 10 mil |
|---|---:|---:|
| Notas | 6.000 | 6.000 |
| Listas válidas | 796 (13,27%) | 5.924 (98,73%) |
| Listas vazias | 0 | 0 |
| Respostas no limite de 512 tokens | 69,77% | 1,23% |
| Acertos | 223 | 27.006 |
| Códigos extras | 8.980 | 63.953 |
| Códigos omitidos | 85.892 | 59.109 |
| Precisão micro | 2,42% | 29,69% |
| Recall micro | 0,26% | 31,36% |
| **F1 micro** | **0,47%** | **30,50%** |
| F1 macro | 0,05% | 2,83% |
| CIDs com algum acerto entre 5.688 distintos | 54 | 720 |
| Latência mediana por nota | 25,39 s | 8,76 s |
| Tempo somado de geração | 34,11 h | 16,50 h |

O adaptador recuperou 27.006 das 86.115 ocorrências de referência e produziu 63.953 previsões extras. O original entregou listas válidas em apenas 796 notas. Pelo protocolo, cada saída inválida gera zero predições, de modo que a comparação inclui tanto o cumprimento do formato quanto a seleção dos códigos.

O F1 micro do adaptador ficou próximo ao da validação (31,08%). O F1 macro foi calculado sobre os 5.688 CIDs presentes nas referências de teste, dos quais 4.968 ficaram sem acerto. Na validação, a média macro abrangia 1.162 CIDs. A contribuição dos códigos raros para o resultado macro do teste exigiria uma análise por frequência nessa amostra.
