package com.fatec.perceptron.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

class ST01CoberturaDeNeoroniosTests {

    private Perceptron perceptron;

    private final double[][] X_AND = {
            { 0, 0 },
            { 0, 1 },
            { 1, 0 },
            { 1, 1 }
    };
    private final int[] y_AND = { 0, 0, 0, 1 };

    /**
     * Taxa de aprendizado 0.1 - é um ponto de partida clássico na literatura e no
     * ensino de aprendizado de máquina
     * equilibrar velocidade e estabilidade - Se for muito alta (ex: 1.0 ou 10.0): O
     * modelo dá "saltos" gigantes a cada
     * erro se for muito baixa (ex: 0.001) o aprendizado será muito lento, podendo
     * levar horas
     * Epocas = 100 determina um limite maximo de tentativas (criterio de parada).
     * Semente fixa garante pesos iniciais reproduzíveis
     */

    @BeforeEach
    void setUp() {
        perceptron = new Perceptron(2, 0.1, 100, new Random(42));
    }

    @Test
    @DisplayName("Deve gerar pesos iniciais determinísticos com semente 42")
    void deveInicializarPesosDeterministicamente() {
        double[] pesos = perceptron.getPesos();
        assertEquals(0.02275, pesos[0], 0.0001);
        assertEquals(0.01832, pesos[1], 0.0001);
    }

    @Test
    @DisplayName("Cobertura de Neurônios: Deve ativar o neurônio (saída > 0) após treinamento")
    void deveAtivarNeuronioComValorMaiorQueZero() {
        // Dado (Given) que o perceptron foi treinado na porta AND
        perceptron.treinar(X_AND, y_AND);

        // Quando (When) submetemos a entrada [1, 1] que deve disparar o neurônio
        int ativacao = perceptron.prever(new double[] { 1.0, 1.0 });

        // Então (Then) a saída do neurônio deve ser maior que zero (ativado = 1)
        assertTrue(ativacao > 0, "O neurônio deveria ter sido ativado (saída > 0)");
        assertEquals(1, ativacao);
    }

    @Test
    @DisplayName("Cobertura de Neurônios: Verifica ativação em todo o conjunto de testes (NC = 100%)")
    void deveAtingirCoberturaTotalDeNeuroniosNoDataset() {
        perceptron.treinar(X_AND, y_AND);

        int neuroniosAtivados = 0;
        int totalNeuronios = 1; // Arquitetura de neurônio único

        // Executa a suíte de entradas buscando ativar o neurônio (saída > 0)
        for (double[] amostra : X_AND) {
            if (perceptron.prever(amostra) > 0) {
                neuroniosAtivados = 1;
            }
        }

        double coberturaNeuronios = (double) neuroniosAtivados / totalNeuronios;
        assertEquals(1.0, coberturaNeuronios, "A cobertura de neurônios deve ser de 100%");
    }

    /**
     * Enquanto o critério clássico de Neuron Coverage exige saída > 0, testar a
     * região inativa (saída == 0)
     * garante a cobertura dos dois ramos da função de ativação degrau (soma >= 0
     * vs. soma < 0).
     */
    @Test
    @DisplayName("Porta AND - Deve retornar 0 (inativo) quando pelo menos uma entrada for 0")
    void deveRetornarZeroParaEntradasDaClasseNegativaAnd() {
        perceptron.treinar(X_AND, y_AND);

        assertEquals(0, perceptron.prever(new double[] { 0.0, 0.0 }));
        assertEquals(0, perceptron.prever(new double[] { 0.0, 1.0 }));
        assertEquals(0, perceptron.prever(new double[] { 1.0, 0.0 }));
    }
}