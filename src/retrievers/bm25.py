##############################################################################
#CAMBIO HECHO POR ALBERTO
from math import log
##############################################################################

from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        self.bm25_matrix = self.GetDocumentsBM25Vectors()
        ##############################################################################

    ##############################################################################
    #CAMBIO HECHO POR ALBERTO
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        number_of_documents = len(self.index.GetDocuments())
        document_frequencies = self.GetDocumentFrequencies()

        inverse_document_frequencies = {}
        for term, document_frequency in document_frequencies.items():
            numerator = number_of_documents + 1
            denominator = document_frequency + 0.5
            inverse_document_frequencies[term] = log(numerator / denominator)

        return inverse_document_frequencies
    ##############################################################################
    
    def GetDocumentLengths(self):
        ##########################################################################
        #CAMBIO HECHO POR ALBERTO
        documents = self.index.GetDocuments()
        document_lengths = {}
        total_length = 0
        for document in documents:
            terms = self.PreprocessText(document.GetText())
            length = len(terms)
            document_lengths[document] = length
            total_length += length

        number_of_documents = len(documents)
        average_document_length = 0.0
        if number_of_documents > 0:
            average_document_length = total_length / number_of_documents

        return document_lengths, average_document_length
        ##############################################################################
    
    ##############################################################################
    #CAMBIO HECHO POR ALBERTO
    def GetDocumentsBM25Vectors(self):
        self.term_to_index = {}
        for column_index, term in enumerate(self.corpus_vocabulary):
            self.term_to_index[term] = column_index

        documents = self.index.GetDocuments()
        matrix = lil_matrix((len(documents), len(self.corpus_vocabulary)), dtype="float32")
        document_lengths, average_length = self.GetDocumentLengths()

        if average_length == 0:
            return matrix.tocsr()

        for row_index, document in enumerate(documents):
            relative_length = document_lengths[document] / average_length
            length_factor = 1 - self.b + self.b * relative_length

            term_counts = self.GetDocumentTermCounts(document)
            for term, count in term_counts.items():
                numerator = count * (self.k1 + 1)
                denominator = count + self.k1 * length_factor
                term_weight = numerator / denominator

                column_index = self.term_to_index[term]
                matrix[row_index, column_index] = term_weight * self.idf[term]

        return matrix.tocsr()
    ##############################################################################
    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        query_vectors = self.QueryToVector(queries)

        document_weights = self.bm25_matrix.T

        sparse_scores = query_vectors.dot(document_weights)

        return sparse_scores.toarray()
        ##############################################################################
