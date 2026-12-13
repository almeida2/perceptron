package com.fatec.perceptron.service;

import java.util.Random;

public class Perceptron {
    private double[] pesos;
    private double bias;
    private double taxaAprendizado;
    private int epocas;

    // Construtor para uso em um padrão determinístico com seed
    public Perceptron(int numEntradas, double taxaAprendizado, int epocas) {
        this(numEntradas, taxaAprendizado, epocas, new Random());
    }

    /**
     * Taxa de aprendizado 0.1 - é um ponto de partida clássico na literatura e no
     * ensino de aprendizado de máquina or
     * // equilibrar velocidade e estabilidade - Se for muito alta (ex: 1.0 ou
     * 10.0): O
     * // modelo dá "saltos" gigantes a cada
     * // erro se for muito baixa (ex: 0.001) o aprendizado será muito lento,
     * podendo
     * // levar horas
     * // Epocas = 100 determina um limite maximo de tentativas (criterio de
     * parada).
     * 
     * @param numEntradas
     * @param taxaAprendizado
     * @param epocas
     * @param random
     */
    public Perceptron(int numEntradas, double taxaAprendizado, int epocas, Random random) {
        this.pesos = new double[numEntradas];
        this.bias = 0.0;
        this.taxaAprendizado = taxaAprendizado;
        this.epocas = epocas;
        // Inicializa pesos com valores pequenos aleatórios
        // Se todos os pesos começarem com o mesmo valor (por exemplo, todos 0.0),
        // todos os neurônios conectados às mesmas entradas receberão o mesmo gradiente
        // e sofrerão exatamente a mesma atualização na primeira iteração.
        for (int i = 0; i < numEntradas; i++) {
            this.pesos[i] = random.nextDouble() * 0.1 - 0.05;
        }
    }

    // Função de ativação degrau (step)
    private int funcaoAtivacao(double soma) {
        return soma >= 0 ? 1 : 0;
    }

    // Predição para uma única amostra
    public int prever(double[] entrada) {
        double soma = bias;
        for (int i = 0; i < pesos.length; i++) {
            soma += pesos[i] * entrada[i];
        }
        return funcaoAtivacao(soma);
    }

    /**
     * Treinamento do modelo - uma época (epoch) representa uma passagem completa
     * por todo o conjunto de dados de treinamento (dataset).
     * Uma Iteração (ou passo): O Perceptron avalia uma única amostra (por exemplo,
     * [0, 0]) e ajusta os pesos se houver erro.
     * Uma Época: O Perceptron avalia todas as 4 amostras (4 iterações) do início ao
     * fim.
     * 
     * @param X
     * @param y
     */
    public void treinar(double[][] X, int[] y) {
        for (int epoca = 0; epoca < epocas; epoca++) {
            int erros = 0;

            for (int i = 0; i < X.length; i++) {
                int saida = prever(X[i]);
                int erro = y[i] - saida;

                if (erro != 0) {
                    // Atualiza pesos e bias
                    for (int j = 0; j < pesos.length; j++) {
                        pesos[j] += taxaAprendizado * erro * X[i][j];
                    }
                    bias += taxaAprendizado * erro;
                    erros++;
                }
            }

            System.out.printf("Época %d - Erros: %d%n", epoca + 1, erros);

            // Critério de parada: zero erros
            if (erros == 0) {
                System.out.println("Convergência atingida na época " + (epoca + 1));
                break;
            }
        }
    }

    public double[] getPesos() {
        return pesos;
    }

    public double getBias() {
        return bias;
    }
}
