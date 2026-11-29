from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        normalized_text = text.lower()

        clean_characters = []
        for character in normalized_text:
            if character.isalnum():
                clean_characters.append(character)
            else:
                clean_characters.append(" ")

        clean_text = "".join(clean_characters)

        return clean_text.split()
        ###############################################################################
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        terms = self.PreprocessText(query)

        vocabulary = []
        seen_terms = set()

        for term in terms:
            if term not in seen_terms:
                vocabulary.append(term)
                seen_terms.add(term)

        return vocabulary
        ##############################################################################

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        text = document.GetText()

        return self.GetQueryVocabulary(text)
        ##############################################################################
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        corpus_vocabulary = set()

        documents = self.index.GetDocuments()
        for document in documents:
            document_vocabulary = self.GetDocumentVocabulary(document)
            corpus_vocabulary.update(document_vocabulary)

        return corpus_vocabulary
        ##############################################################################

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        
        La función recorre los documentos y llama a GetDocumentVocabulary para obtener los términos únicos de cada uno. 
        Por cada término, inicializa su contador en cero si aparece por primera vez y luego suma uno. 

        Así, gato suma uno por cada documento que lo contiene, aunque aparezca varias veces dentro del mismo documento.
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        document_frequencies = {}

        for document in self.index.GetDocuments():
            document_vocabulary = self.GetDocumentVocabulary(document)
            for term in document_vocabulary:
                if term not in document_frequencies:
                    document_frequencies[term] = 0
                document_frequencies[term] += 1

        return document_frequencies
        ##############################################################################
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        number_of_documents = len(self.index.GetDocuments())

        document_frequencies = self.GetDocumentFrequencies()
        inverse_document_frequencies = {}

        for term, document_frequency in document_frequencies.items():
            ratio = number_of_documents / document_frequency
            inverse_document_frequencies[term] = float(np.log(ratio))

        return inverse_document_frequencies
        ##############################################################################
    
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        text = document.GetText()
        terms = self.PreprocessText(text)

        term_counts = {}
        for term in terms:
            if term not in term_counts:
                term_counts[term] = 0
            term_counts[term] += 1

        return term_counts
        ##############################################################################

    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        self.term_to_index = {}
        for column_index, term in enumerate(self.corpus_vocabulary):
            self.term_to_index[term] = column_index

        documents = self.index.GetDocuments()
        n_documents = len(documents)
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        for row_index, document in enumerate(documents):
            term_counts = self.GetDocumentTermCounts(document)
            if not term_counts:
                continue

            max_term_count = max(term_counts.values())
            for term, count in term_counts.items():
                term_frequency = count / max_term_count
                
                weight = term_frequency * self.idf[term]
                column_index = self.term_to_index[term]
                tfidf_matrix[row_index, column_index] = weight

        return tfidf_matrix.tocsr()
        ##############################################################################
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO
        number_of_queries = len(queries)
        number_of_terms = len(self.corpus_vocabulary)
        query_vector = lil_matrix((number_of_queries, number_of_terms), dtype=np.float32)

        for row_index, query in enumerate(queries):
            terms = self.PreprocessText(query)
            for term in terms:
                if term in self.term_to_index:
                    column_index = self.term_to_index[term]
                    query_vector[row_index, column_index] += 1

        return query_vector.tocsr()
        ##############################################################################

    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        ##############################################################################
        #CAMBIO HECHO POR ALBERTO

        query_vectors = self.QueryToVector(queries)

        
      
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray()

        return scores
        ##############################################################################
    
