# Previsão de Doença Cardíaca usando Random Forest

Este projeto contém a análise exploratória, pré-processamento, modelagem e avaliação de um modelo de Machine Learning (Random Forest) desenvolvido para prever a probabilidade de doença cardíaca com base no dataset Cleveland do UCI Machine Learning Repository.

## 🚀 Como Executar

O projeto foi implementado em Python puro para facilitar a execução sem a necessidade de um ambiente Jupyter.

1. Instale as dependências necessárias:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Execute o script principal:
   ```bash
   python atividade_random_forest.py
   ```
   *O script baixará os dados automaticamente e exibirá os gráficos passo a passo. Feche a janela do gráfico atual para que o programa continue a execução.*

---

## 📝 Respostas Discursivas da Atividade

As seções a seguir respondem às questões teóricas e analíticas solicitadas na atividade:

### Parte 1: Exploração de Dados

**Questão 1c) Existe disparidade de gênero na incidência de doença cardíaca neste dataset? Qual o possível viés?**
Sim, os dados indicam uma disparidade de gênero. Há uma amostragem desproporcional com muito mais homens (código 1) do que mulheres (código 0) no conjunto de dados. O possível viés (selection bias) é que o modelo aprenderá padrões predominantes no sexo masculino, o que pode resultar em uma precisão ou sensibilidade inferior ao diagnosticar pacientes do sexo feminino na prática clínica.

### Parte 3: Modelagem e Avaliação

**Questão 5a) O hospital prioriza NÃO DEIXAR DE DETECTAR pacientes doentes. Qual métrica é mais importante: Precision ou Recall? Justifique.**
O **Recall (Sensibilidade)** é a métrica mais importante neste cenário. Em um contexto de saúde, o Recall mede a capacidade do modelo de identificar corretamente todos os casos positivos (pessoas doentes). Maximizar o Recall minimiza os falsos negativos (dizer que alguém está saudável quando na verdade está doente), o que é crítico pois um falso negativo pode custar a vida de um paciente que ficará sem tratamento. Falsos positivos (um paciente saudável ir para exames adicionais) são aceitáveis para evitar mortes.

**Questão 5c) Explique a diferença entre Acurácia e AUC-ROC. Em que cenário a acurácia pode ser enganosa?**
A **Acurácia** mede a porcentagem total de acertos do modelo (verdadeiros positivos + verdadeiros negativos) sobre o total de casos. A **AUC-ROC** mede a capacidade do modelo de separar e distinguir entre as classes independentemente de um limiar de decisão. 
A acurácia é enganosa em **conjuntos de dados desbalanceados**. Por exemplo, se 99% dos pacientes forem saudáveis e 1% for doente, um modelo que apenas chute "saudável" para todos terá 99% de acurácia, mas AUC de 0.5 (aleatório), falhando completamente em sua função de detectar os doentes.

### Parte 4: Interpretação e Otimização

**Questão 6c) A feature sex (gênero) tem alta importância. Isso representa um VIÉS ALGORÍTMICO? Discuta as implicações éticas de usar gênero como preditor em modelos médicos.**
Ter alta importância pode ser reflexo tanto de fatores biológicos reais (incidência diferente entre gêneros) quanto de um viés algorítmico, devido ao desbalanceamento nos dados coletados (mais homens no dataset). O uso do gênero como preditor pode ter implicações éticas graves se o modelo começar a negligenciar ou classificar erroneamente as mulheres, atrasando seus diagnósticos. Eticamente, a equipe deve monitorar o desempenho para ambos os grupos demográficos separadamente, garantindo equidade e justiça algorítmica.

### Parte 5: Aplicação Prática

**Questão 8c) O modelo pode ser usado como DIAGNÓSTICO DEFINITIVO? Qual o papel do médico neste cenário?**
Não. O modelo atua como uma ferramenta de **Apoio à Decisão Clínica (Clinical Decision Support System - CDSS)** para auxiliar na triagem e no apontamento de riscos. O diagnóstico definitivo requer anamnese, exames clínicos, histórico familiar detalhado e o julgamento humano. O papel do médico é usar a predição da IA como mais uma evidência (como se fosse um exame) para compor a sua decisão final, sempre de forma crítica.

### Parte 6: Reflexão e Discussão

**Questão 9a) Viés de Gênero e Algorítmico: Se o dataset tiver predominantemente homens, o modelo pode ter desempenho inferior para mulheres? Como detectar e mitigar esse viés?**
Sim. Um modelo exposto majoritariamente a homens pode não captar sintomas ou padrões cardíacos que se manifestem de forma diferente em mulheres. Para detectar isso, avalia-se as métricas de performance (Recall, F1) fatiando o dataset por gênero. Para mitigar, pode-se usar técnicas de oversampling/undersampling (como SMOTE), coleta de mais dados de pacientes femininas ou a criação de modelos segmentados.

**Questão 9b) Implantação em Produção (MLOps): O hospital quer implantar o modelo em produção. Quais desafios técnicos e éticos devem ser considerados?**
*Técnicos:* Garantir a estabilidade da API, tempo de resposta baixo, monitoramento do data drift (mudança nas características dos pacientes ao longo do tempo), retreino periódico e integração segura com o prontuário eletrônico.
*Éticos:* Obtenção do consentimento dos pacientes para o uso dos dados, manter anonimização (LGPD/HIPAA) e garantir que o modelo ofereça explicabilidade (interpretabilidade) para que o médico compreenda por que o alerta foi gerado.

**Questão 9c) Comunicação com Stakeholders: Como você explicaria o funcionamento do Random Forest para um médico cardiologista sem formação em computação?**
Pense no Random Forest como um "conselho de médicos". Se você tem um caso complexo, não pergunta a apenas um médico, mas a 100 especialistas de áreas levemente diferentes. Cada especialista olha os exames do paciente e dá seu voto (Doente ou Saudável). No final, ganha o diagnóstico que a maioria votar. O Random Forest faz isso, criando centenas de "árvores de decisão" (regras simples de sim/não) em cima dos dados, o que resulta em um diagnóstico final mais preciso, seguro e menos propenso a erros isolados.
