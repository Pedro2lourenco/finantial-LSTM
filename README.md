# Previsão de Preços de Ações utilizando LSTM (PETR4.SA)

Este repositório contém as instruções e o fluxo de trabalho de um script em Python projetado para prever o preço de fechamento das ações da Petrobras (PETR4.SA) utilizando uma Rede Neural do tipo Long Short-Term Memory (LSTM).

O projeto extrai dados históricos diretamente do Yahoo Finance, treina o modelo de aprendizado profundo e realiza uma projeção para os próximos 1000 dias úteis, gerando um gráfico comparativo ao final do processo.

---

## Funcionalidades

* **Extração Automatizada de Dados:** Utiliza a biblioteca `yfinance` para baixar o histórico de cotações da ação especificada em um período determinado.
* **Pré-processamento e Escalonamento:** Transforma e normaliza os dados de fechamento entre 0 e 1 utilizando o `MinMaxScaler` para otimizar o treinamento da rede neural.
* **Estruturação em Janelas de Tempo (Look Back):** Organiza o histórico de preços em sequências de 60 dias para prever o valor do dia seguinte, capturando tendências de curto a médio prazo.
* **Modelagem Deep Learning:** Implementa um modelo sequencial em TensorFlow/Keras com uma camada LSTM seguida de uma camada Densa.
* **Previsão em Cadeia (Forecasting):** Alimenta as próprias previsões do modelo iterativamente como entrada para projetar o preço da ação no futuro.
* **Visualização de Dados:** Gera um gráfico de alta qualidade estilizado (fonte serifada, formatação técnica de eixos) usando `matplotlib` para comparar o histórico real com a projeção de preços.

---

## Pré-requisitos

Para executar o script, é necessário ter o Python instalado em seu ambiente, juntamente com as seguintes bibliotecas:

* `yfinance`
* `matplotlib`
* `numpy`
* `pandas`
* `scikit-learn`
* `tensorflow`

Você pode instalar todas as dependências utilizando o gerenciador de pacotes do Python:

```bash
pip install yfinance matplotlib numpy pandas scikit-learn tensorflow

```

---

## Como Utilizar

1. **Configuração Inicial:** Certifique-se de que todas as bibliotecas dependentes foram instaladas corretamente no seu ambiente de desenvolvimento.
2. **Execução:** Execute o arquivo Python contendo o código. O download dos dados ocorrerá de forma silenciosa.
3. **Treinamento:** O modelo passará por 10 épocas de treinamento. Você verá o progresso do ajuste do modelo no terminal, indicando a perda (loss) do Erro Quadrático Médio (MSE).
4. **Resultado:** Após o término do loop de previsão de 1000 dias, uma janela do `matplotlib` será aberta exibindo o gráfico com a curva histórica em preto e a projeção em vermelho tracejado.

---

## Estrutura do Modelo Neural

O modelo arquitetado é focado em prever séries temporais univariadas. Suas características técnicas são:

* **Input Layer:** Recebe blocos de dados no formato tridimensional esperado pela rede recorrente `(look_back, 1)`.
* **LSTM Layer:** 50 unidades de memória para capturar dependências temporais na série de preços.
* **Output Layer:** Uma camada Densa com 1 neurônio, responsável por emitir o preço previsto (em escala normalizada).
* **Otimizador e Função de Perda:** Compilado com o otimizador `adam` e validado através da métrica de `mean_squared_error`.

---

## Limitações e Aviso Legal

**Atenção:** Este código foi desenvolvido exclusivamente para fins educacionais, acadêmicos e de experimentação em Machine Learning.

* Prever o mercado financeiro com alta precisão utilizando apenas o preço histórico é um problema complexo e não determinístico.
* O modelo de previsão recursiva utilizado neste projeto tende a estabilizar ou criar tendências contínuas em previsões de longo prazo (como 1000 dias), pois pequenas imprecisões se acumulam rapidamente ao usar previsões passadas como entradas futuras.
* **As projeções geradas por este script não devem, sob nenhuma circunstância, ser utilizadas como recomendação de compra, venda ou retenção de ativos financeiros.** O autor não se responsabiliza por eventuais perdas financeiras.