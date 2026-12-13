package com.fatec.perceptron.service;

/*  Treinamento da porta and@author guilherme
 *
 */
public class ValidaPerceptron {
    public static void main(String[] args) {
        // Dataset: porta lógica AND
        double[][] X = {
                { 0, 0 },
                { 0, 1 },
                { 1, 0 },
                { 1, 1 }
        };
        int[] y = { 0, 0, 0, 1 };

        // Cria o Perceptron: 2 entradas, taxa 0.1, 100 épocas
        // Taxa de aprendizado 0.1 - é um ponto de partida clássico na literatura e no
        // ensino de aprendizado de máquina or
        // equilibrar velocidade e estabilidade - Se for muito alta (ex: 1.0 ou 10.0): O
        // modelo dá "saltos" gigantes a cada
        // erro se for muito baixa (ex: 0.001) o aprendizado será muito lento, podendo
        // levar horas
        // Epocas = 100 determina um limite maximo de tentativas (criterio de parada).
        Perceptron p = new Perceptron(2, 0.1, 100);
        p.treinar(X, y);

        // Exibe resultados
        System.out.println("\n--- Resultados ---");
        System.out.printf("Pesos: w1=%.4f, w2=%.4f | Bias=%.4f%n",
                p.getPesos()[0], p.getPesos()[1], p.getBias());

        System.out.println("\nTestes:");
        for (int i = 0; i < X.length; i++) {
            int previsto = p.prever(X[i]);
            System.out.printf("%.0f AND %.0f -> previsto=%d (esperado=%d) %s%n",
                    X[i][0], X[i][1], previsto, y[i],
                    previsto == y[i] ? "✓" : "✗");
        }
    }
}
